//! Blender live link: a localhost TCP bridge to the `pixforge_livelink`
//! Blender add-on (`blender/pixforge_livelink.py`).
//!
//! Blender streams the linked object's evaluated mesh whenever its geometry
//! changes (and its existing base-colour image once, to seed the first
//! layer); PixForge streams the painted maps back as you paint, and the
//! add-on writes them into images wired into a Principled BSDF. Paint lives
//! in UV space, so a geometry update keeps every layer as long as the UVs
//! stay put.
//!
//! Frames (little-endian): `b"PXLL"`, kind `u8`, payload length `u32`,
//! payload.
//!
//! | kind | direction | payload |
//! | --- | --- | --- |
//! | 1 HELLO | both | protocol `u32`, then a UTF-8 description |
//! | 2 MESH | Blender → | name (`u32` len + UTF-8), vertex count `u32`, index count `u32`, positions `f32x3`, normals `f32x3`, uvs `f32x2`, indices `u32` |
//! | 3 IMAGE | Blender → | name (`u32` len + UTF-8), width `u32`, height `u32`, RGBA8 rows top-down |
//! | 4 TEXTURES | → Blender | width `u32`, height `u32`, count `u8`, then per map: kind `u8` and RGBA8 rows top-down |
//! | 5 UNWRAP | → Blender | angle limit `f32` (degrees), island margin `f32` (UV units): run Smart UV Project into a "PixForge UV" map |
//! | 6 UNWRAPPED | Blender → | same as MESH: the geometry after an UNWRAP, so PixForge re-bakes its paint onto it |
//! | 7 STATUS | Blender → | UTF-8 message for the status line (e.g. why an unwrap failed) |
//!
//! Geometry arrives already in PixForge's space (glTF: Y up, UV origin top
//! left); the add-on does the conversion. The server binds 127.0.0.1 only
//! and every frame is untrusted: sizes are capped, counts are checked
//! against the payload and the mesh goes through the same validation as a
//! project file before it reaches the BVH.

use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use crate::io::{Layer, MeshData, TextureData};

pub const PROTOCOL: u32 = 1;
pub const DEFAULT_PORT: u16 = 9877;
const MAGIC: &[u8; 4] = b"PXLL";

const KIND_HELLO: u8 = 1;
const KIND_MESH: u8 = 2;
const KIND_IMAGE: u8 = 3;
const KIND_TEXTURES: u8 = 4;
const KIND_UNWRAP: u8 = 5;
const KIND_UNWRAPPED: u8 = 6;
const KIND_STATUS: u8 = 7;

/// Largest frame accepted: 16M vertices of mesh data fits comfortably.
const MAX_FRAME: usize = 768 << 20;
const MAX_VERTICES: usize = 16_000_000;
const MAX_IMAGE_SIDE: u32 = 8192;
const MAX_NAME: usize = 256;

/// Map kinds in a TEXTURES frame, matching the add-on.
pub const MAP_BASE_COLOR: u8 = 0;
pub const MAP_ORM: u8 = 1;
pub const MAP_NORMAL: u8 = 2;
pub const MAP_EMISSIVE: u8 = 3;

/// A message from Blender, already validated.
#[derive(Debug)]
pub enum Incoming {
    Connected {
        client: String,
    },
    Disconnected {
        reason: String,
    },
    /// The linked object's geometry (no layers).
    Mesh {
        object: String,
        mesh: MeshData,
    },
    /// The object's current base-colour image, sent before its first mesh.
    Image {
        object: String,
        texture: TextureData,
    },
    /// The geometry after an UNWRAP request: same triangles, new UVs.
    Unwrapped {
        object: String,
        mesh: MeshData,
    },
    /// A message from the add-on for the status line.
    Status(String),
}

/// A layer stack to flatten and send: the layers, the longest side to send
/// them at (0 = full size) and the pixel look to apply.
type TextureJob = (Vec<Layer>, u32, Option<Arc<crate::pixel::Look>>);

/// Latest layer stack waiting to be sent, shared with the writer thread.
#[derive(Default)]
struct Outbox {
    pending: Option<TextureJob>,
    /// Small control frames (kind, payload), sent before any textures.
    control: Vec<(u8, Vec<u8>)>,
    /// Bumped per connection, so a writer from an old connection exits.
    session: u64,
}

/// A running live-link server. Dropping it stops the server and closes the
/// connection.
pub struct LiveLink {
    port: u16,
    rx: Receiver<Incoming>,
    outbox: Arc<(Mutex<Outbox>, Condvar)>,
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    /// The open connection, so `Drop` can unblock its reader.
    stream: Arc<Mutex<Option<TcpStream>>>,
}

impl LiveLink {
    /// Listens on `127.0.0.1:port`. `wake` is called from the network
    /// threads whenever a message arrives, to repaint the UI.
    pub fn start(port: u16, wake: impl Fn() + Send + Sync + 'static) -> io::Result<Self> {
        let listener = TcpListener::bind(("127.0.0.1", port))?;
        let port = listener.local_addr()?.port();
        listener.set_nonblocking(true)?;
        let (tx, rx) = mpsc::channel();
        let outbox = Arc::new((Mutex::new(Outbox::default()), Condvar::new()));
        let stop = Arc::new(AtomicBool::new(false));
        let connected = Arc::new(AtomicBool::new(false));
        let stream = Arc::new(Mutex::new(None));
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(wake);
        {
            let (outbox, stop, connected, stream) = (
                outbox.clone(),
                stop.clone(),
                connected.clone(),
                stream.clone(),
            );
            std::thread::Builder::new()
                .name("pixforge-livelink".to_string())
                .spawn(move || accept_loop(listener, tx, outbox, stop, connected, stream, wake))?;
        }
        Ok(Self {
            port,
            rx,
            outbox,
            stop,
            connected,
            stream,
        })
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Relaxed)
    }

    /// Messages received since the last call.
    pub fn poll(&self) -> Vec<Incoming> {
        self.rx.try_iter().collect()
    }

    /// Queues the layer stack for sending, replacing anything not yet sent:
    /// a slow Blender only ever gets the newest state. Maps are capped at
    /// `max_side` texels on their longest side (0 = full size).
    pub fn send_layers(
        &self,
        layers: Vec<Layer>,
        max_side: u32,
        look: Option<Arc<crate::pixel::Look>>,
    ) {
        let (lock, cv) = &*self.outbox;
        if let Ok(mut o) = lock.lock() {
            o.pending = Some((layers, max_side, look));
            cv.notify_all();
        }
    }
}

impl LiveLink {
    /// Asks Blender to Smart UV Project the linked object (angle limit in
    /// degrees, margin in UV units). It answers with UNWRAPPED or STATUS.
    pub fn request_unwrap(&self, angle_limit: f32, margin: f32) {
        let mut payload = angle_limit.to_le_bytes().to_vec();
        payload.extend_from_slice(&margin.to_le_bytes());
        let (lock, cv) = &*self.outbox;
        if let Ok(mut o) = lock.lock() {
            o.control.push((KIND_UNWRAP, payload));
            cv.notify_all();
        }
    }
}

impl Drop for LiveLink {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Ok(mut s) = self.stream.lock() {
            if let Some(s) = s.take() {
                let _ = s.shutdown(Shutdown::Both);
            }
        }
        let (lock, cv) = &*self.outbox;
        if let Ok(mut o) = lock.lock() {
            o.session += 1;
        }
        cv.notify_all();
    }
}

fn accept_loop(
    listener: TcpListener,
    tx: Sender<Incoming>,
    outbox: Arc<(Mutex<Outbox>, Condvar)>,
    stop: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    current: Arc<Mutex<Option<TcpStream>>>,
    wake: Arc<dyn Fn() + Send + Sync>,
) {
    while !stop.load(Ordering::Relaxed) {
        let stream = match listener.accept() {
            Ok((s, _)) => s,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(100));
                continue;
            }
            Err(_) => {
                std::thread::sleep(Duration::from_millis(250));
                continue;
            }
        };
        // One Blender at a time: a new connection replaces the old one.
        if let Ok(mut cur) = current.lock() {
            if let Some(old) = cur.take() {
                let _ = old.shutdown(Shutdown::Both);
            }
            *cur = stream.try_clone().ok();
        }
        let _ = stream.set_nonblocking(false);
        let _ = stream.set_nodelay(true);
        let session = {
            let (lock, cv) = &*outbox;
            let mut o = lock.lock().unwrap_or_else(|e| e.into_inner());
            o.session += 1;
            cv.notify_all();
            o.session
        };
        let Ok(write_half) = stream.try_clone() else {
            continue;
        };
        {
            let (outbox, stop) = (outbox.clone(), stop.clone());
            let _ = std::thread::Builder::new()
                .name("pixforge-livelink-tx".to_string())
                .spawn(move || writer_loop(write_half, outbox, session, stop));
        }
        {
            let (tx, connected, wake, outbox) =
                (tx.clone(), connected.clone(), wake.clone(), outbox.clone());
            let _ = std::thread::Builder::new()
                .name("pixforge-livelink-rx".to_string())
                .spawn(move || {
                    connected.store(true, Ordering::Relaxed);
                    let reason = reader_loop(stream, &tx, &*wake)
                        .err()
                        .map_or_else(|| "Blender disconnected".to_string(), |e| e.to_string());
                    // Only the newest connection reports its end.
                    let current = outbox.0.lock().map(|o| o.session).unwrap_or(0) == session;
                    if current {
                        connected.store(false, Ordering::Relaxed);
                        let _ = tx.send(Incoming::Disconnected { reason });
                        wake();
                    }
                });
        }
    }
}

fn reader_loop(
    mut stream: TcpStream,
    tx: &Sender<Incoming>,
    wake: &(dyn Fn() + Send + Sync),
) -> io::Result<()> {
    let mut hello = false;
    loop {
        let Some((kind, payload)) = read_frame(&mut stream)? else {
            return Ok(());
        };
        if !hello && kind != KIND_HELLO {
            return Err(invalid("expected HELLO first"));
        }
        let msg = parse_message(kind, &payload)?;
        if let Some(msg) = msg {
            if matches!(msg, Incoming::Connected { .. }) {
                hello = true;
            }
            if tx.send(msg).is_err() {
                return Ok(());
            }
            wake();
        }
    }
}

enum Job {
    Control(Vec<(u8, Vec<u8>)>),
    Textures(TextureJob),
}

fn writer_loop(
    mut stream: TcpStream,
    outbox: Arc<(Mutex<Outbox>, Condvar)>,
    session: u64,
    stop: Arc<AtomicBool>,
) {
    let mut hello = PROTOCOL.to_le_bytes().to_vec();
    hello.extend_from_slice(concat!("PixForge ", env!("CARGO_PKG_VERSION")).as_bytes());
    if write_frame(&mut stream, KIND_HELLO, &hello).is_err() {
        return;
    }
    let (lock, cv) = &*outbox;
    loop {
        let job = {
            let mut o = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if o.session != session || stop.load(Ordering::Relaxed) {
                    return;
                }
                if !o.control.is_empty() {
                    break Job::Control(std::mem::take(&mut o.control));
                }
                if let Some(job) = o.pending.take() {
                    break Job::Textures(job);
                }
                o = cv.wait(o).unwrap_or_else(|e| e.into_inner());
            }
        };
        match job {
            Job::Control(frames) => {
                for (kind, payload) in frames {
                    if write_frame(&mut stream, kind, &payload).is_err() {
                        return;
                    }
                }
            }
            Job::Textures((layers, max_side, look)) => {
                let Some(payload) = textures_payload(layers, max_side, look) else {
                    continue;
                };
                if write_frame(&mut stream, KIND_TEXTURES, &payload).is_err() {
                    return;
                }
            }
        }
    }
}

/// Flattens `layers` into the glTF-style maps the add-on wires up: base
/// colour, ORM, OpenGL normal and emissive.
pub fn textures_payload(
    mut layers: Vec<Layer>,
    max_side: u32,
    mut look: Option<Arc<crate::pixel::Look>>,
) -> Option<Vec<u8>> {
    let longest = layers
        .first()
        .map_or(0, |l| l.texture.width.max(l.texture.height));
    if max_side > 0 && longest > max_side {
        // Smaller maps keep the same art: the pixel size shrinks with them.
        if let Some(l) = look.as_mut() {
            *l = Arc::new(l.scaled(max_side as f32 / longest as f32));
        }
        for l in &mut layers {
            l.texture = crate::io::resize_atlas(&l.texture, max_side);
            if let Some(m) = l.mask.as_mut() {
                *m = crate::io::resize_atlas(m, max_side);
            }
            if let Some(p) = l.pattern.as_mut() {
                let p = std::sync::Arc::make_mut(p);
                p.height = crate::io::resize_atlas(&p.height, max_side);
            }
        }
    }
    let mesh = MeshData {
        layers,
        look,
        ..Default::default()
    };
    let set = crate::export::texture_set(&mesh, crate::export::ExportPreset::Gltf, "live")?;
    let kind_of = |name: &str| {
        if name.ends_with("_BaseColor.png") {
            Some(MAP_BASE_COLOR)
        } else if name.ends_with("_OcclusionRoughnessMetallic.png") {
            Some(MAP_ORM)
        } else if name.ends_with("_Normal.png") {
            Some(MAP_NORMAL)
        } else if name.ends_with("_Emissive.png") {
            Some(MAP_EMISSIVE)
        } else {
            None
        }
    };
    let maps: Vec<_> = set
        .maps
        .iter()
        .filter_map(|m| kind_of(&m.file_name).map(|k| (k, &m.rgba)))
        .collect();
    let mut out = Vec::with_capacity(9 + maps.len() * (1 + (set.width * set.height * 4) as usize));
    out.extend_from_slice(&set.width.to_le_bytes());
    out.extend_from_slice(&set.height.to_le_bytes());
    out.push(maps.len() as u8);
    for (kind, rgba) in maps {
        out.push(kind);
        out.extend_from_slice(rgba);
    }
    Some(out)
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// Reads one frame; `None` on a clean end of stream between frames.
fn read_frame(r: &mut impl Read) -> io::Result<Option<(u8, Vec<u8>)>> {
    let mut header = [0u8; 9];
    let mut got = 0;
    while got < header.len() {
        match r.read(&mut header[got..])? {
            0 if got == 0 => return Ok(None),
            0 => return Err(io::ErrorKind::UnexpectedEof.into()),
            n => got += n,
        }
    }
    if &header[..4] != MAGIC {
        return Err(invalid("not a PixForge live-link stream"));
    }
    let kind = header[4];
    let len = u32::from_le_bytes(header[5..9].try_into().unwrap()) as usize;
    if len > MAX_FRAME {
        return Err(invalid("frame too large"));
    }
    // Grow with the data actually received, never by the claimed length.
    let mut payload = Vec::new();
    r.take(len as u64).read_to_end(&mut payload)?;
    if payload.len() != len {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(Some((kind, payload)))
}

fn write_frame(w: &mut impl Write, kind: u8, payload: &[u8]) -> io::Result<()> {
    let len = u32::try_from(payload.len()).map_err(|_| invalid("frame too large"))?;
    w.write_all(MAGIC)?;
    w.write_all(&[kind])?;
    w.write_all(&len.to_le_bytes())?;
    w.write_all(payload)?;
    w.flush()
}

/// Little-endian cursor over a payload.
struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| invalid("overflow"))?;
        let s = self
            .data
            .get(self.pos..end)
            .ok_or_else(|| invalid("truncated"))?;
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn name(&mut self) -> io::Result<String> {
        let n = self.u32()? as usize;
        if n > MAX_NAME {
            return Err(invalid("name too long"));
        }
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| invalid("bad utf8"))
    }
    fn f32s(&mut self, n: usize) -> io::Result<Vec<f32>> {
        let bytes = self.take(n.checked_mul(4).ok_or_else(|| invalid("overflow"))?)?;
        let v: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if v.iter().all(|x| x.is_finite()) {
            Ok(v)
        } else {
            Err(invalid("non-finite vertex data"))
        }
    }
    fn rest(&self) -> &'a [u8] {
        &self.data[self.pos..]
    }
}

/// Parses one Blender → PixForge frame. Unknown kinds are skipped (`None`)
/// so a newer add-on can add messages.
pub fn parse_message(kind: u8, payload: &[u8]) -> io::Result<Option<Incoming>> {
    let mut c = Cursor {
        data: payload,
        pos: 0,
    };
    match kind {
        KIND_HELLO => {
            let protocol = c.u32()?;
            if protocol != PROTOCOL {
                return Err(invalid(&format!(
                    "add-on speaks protocol {protocol}, PixForge speaks {PROTOCOL}: update the add-on"
                )));
            }
            let client = String::from_utf8_lossy(c.rest())
                .chars()
                .take(MAX_NAME)
                .collect();
            Ok(Some(Incoming::Connected { client }))
        }
        KIND_MESH | KIND_UNWRAPPED => {
            let object = c.name()?;
            let nv = c.u32()? as usize;
            let ni = c.u32()? as usize;
            if nv == 0 || nv > MAX_VERTICES || ni == 0 || !ni.is_multiple_of(3) {
                return Err(invalid("bad vertex or index count"));
            }
            // Exact size check before any allocation sized by the counts.
            let need = nv as u64 * 32 + ni as u64 * 4;
            if (c.rest().len() as u64) != need {
                return Err(invalid("mesh payload size mismatch"));
            }
            let p = c.f32s(nv * 3)?;
            let n = c.f32s(nv * 3)?;
            let uv = c.f32s(nv * 2)?;
            let idx_bytes = c.take(ni * 4)?;
            let indices: Vec<u32> = idx_bytes
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            if indices.iter().any(|&i| i as usize >= nv) {
                return Err(invalid("index out of range"));
            }
            let v3 = |s: &[f32]| s.chunks_exact(3).map(glam::Vec3::from_slice).collect();
            let mesh = MeshData {
                positions: v3(&p),
                normals: v3(&n),
                uvs: uv.chunks_exact(2).map(|t| (t[0], t[1])).collect(),
                indices,
                ..Default::default()
            };
            Ok(Some(if kind == KIND_UNWRAPPED {
                Incoming::Unwrapped { object, mesh }
            } else {
                Incoming::Mesh { object, mesh }
            }))
        }
        KIND_IMAGE => {
            let object = c.name()?;
            let (w, h) = (c.u32()?, c.u32()?);
            if w == 0 || h == 0 || w > MAX_IMAGE_SIDE || h > MAX_IMAGE_SIDE {
                return Err(invalid("bad image size"));
            }
            let rgba = c.rest();
            if rgba.len() as u64 != w as u64 * h as u64 * 4 {
                return Err(invalid("image payload size mismatch"));
            }
            Ok(Some(Incoming::Image {
                object,
                texture: TextureData {
                    width: w,
                    height: h,
                    rgba: rgba.to_vec(),
                },
            }))
        }
        KIND_STATUS => Ok(Some(Incoming::Status(
            String::from_utf8_lossy(payload).chars().take(512).collect(),
        ))),
        _ => Ok(None),
    }
}

/// Encodes a MESH frame payload, as the add-on does (tests and tools).
#[cfg(test)]
fn encode_mesh(object: &str, mesh: &MeshData) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(object.len() as u32).to_le_bytes());
    out.extend_from_slice(object.as_bytes());
    out.extend_from_slice(&(mesh.positions.len() as u32).to_le_bytes());
    out.extend_from_slice(&(mesh.indices.len() as u32).to_le_bytes());
    for v in mesh.positions.iter().chain(&mesh.normals) {
        for c in v.to_array() {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    for (u, v) in &mesh.uvs {
        out.extend_from_slice(&u.to_le_bytes());
        out.extend_from_slice(&v.to_le_bytes());
    }
    for i in &mesh.indices {
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hello() -> Vec<u8> {
        let mut p = PROTOCOL.to_le_bytes().to_vec();
        p.extend_from_slice(b"Blender 4.2");
        p
    }

    #[test]
    fn mesh_round_trips_and_hostile_meshes_are_rejected() {
        let sphere = MeshData::uv_sphere(0.5, 4, 6);
        let payload = encode_mesh("Cube", &sphere);
        let Some(Incoming::Mesh { object, mesh }) = parse_message(KIND_MESH, &payload).unwrap()
        else {
            panic!("not a mesh");
        };
        assert_eq!(object, "Cube");
        assert_eq!(mesh.positions, sphere.positions);
        assert_eq!(mesh.uvs, sphere.uvs);
        assert_eq!(mesh.indices, sphere.indices);

        let mut bad_index = sphere.clone();
        bad_index.indices[0] = 10_000;
        assert!(parse_message(KIND_MESH, &encode_mesh("x", &bad_index)).is_err());
        let mut nan = sphere.clone();
        nan.positions[0].x = f32::NAN;
        assert!(parse_message(KIND_MESH, &encode_mesh("x", &nan)).is_err());
        assert!(parse_message(KIND_MESH, &payload[..payload.len() - 1]).is_err());
        // A huge claimed count with a tiny payload fails before allocating.
        let mut lie = payload.clone();
        lie[8..12].copy_from_slice(&(MAX_VERTICES as u32).to_le_bytes());
        assert!(parse_message(KIND_MESH, &lie).is_err());
        assert!(parse_message(KIND_MESH, &[]).is_err());
    }

    #[test]
    fn hello_checks_the_protocol_and_unknown_kinds_are_skipped() {
        assert!(matches!(
            parse_message(KIND_HELLO, &hello()).unwrap(),
            Some(Incoming::Connected { .. })
        ));
        assert!(parse_message(KIND_HELLO, &99u32.to_le_bytes()).is_err());
        assert!(parse_message(200, b"whatever").unwrap().is_none());
    }

    #[test]
    fn image_sizes_are_checked() {
        let mut p = 4u32.to_le_bytes().to_vec();
        p.extend_from_slice(b"Cube");
        p.extend_from_slice(&2u32.to_le_bytes());
        p.extend_from_slice(&1u32.to_le_bytes());
        p.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(matches!(
            parse_message(KIND_IMAGE, &p).unwrap(),
            Some(Incoming::Image { .. })
        ));
        assert!(parse_message(KIND_IMAGE, &p[..p.len() - 1]).is_err());
    }

    #[test]
    fn frames_round_trip_and_reject_garbage() {
        let mut buf = Vec::new();
        write_frame(&mut buf, KIND_HELLO, &hello()).unwrap();
        let mut r = &buf[..];
        let (kind, payload) = read_frame(&mut r).unwrap().unwrap();
        assert_eq!((kind, payload), (KIND_HELLO, hello()));
        assert!(read_frame(&mut r).unwrap().is_none(), "clean end");
        assert!(read_frame(&mut &b"HTTP/1.1 200"[..]).is_err());
        let mut huge = MAGIC.to_vec();
        huge.push(KIND_MESH);
        huge.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(read_frame(&mut &huge[..]).is_err());
        assert!(read_frame(&mut &buf[..buf.len() - 1]).is_err(), "truncated");
    }

    #[test]
    fn textures_payload_holds_four_capped_maps() {
        let layers = vec![Layer::blank("l", 64, 32, [10, 20, 30, 255])];
        let p = textures_payload(layers, 16, None).unwrap();
        let (w, h) = (
            u32::from_le_bytes(p[0..4].try_into().unwrap()),
            u32::from_le_bytes(p[4..8].try_into().unwrap()),
        );
        assert_eq!((w, h), (16, 8));
        assert_eq!(p[8], 4);
        let map = (w * h * 4) as usize;
        assert_eq!(p.len(), 9 + 4 * (1 + map));
        let kinds: Vec<u8> = (0..4).map(|i| p[9 + i * (1 + map)]).collect();
        assert_eq!(kinds, [MAP_BASE_COLOR, MAP_ORM, MAP_NORMAL, MAP_EMISSIVE]);
        assert_eq!(&p[10..14], &[10, 20, 30, 255]);
    }

    /// Runs the add-on's own encoder/decoder (blender/test_livelink.py) so
    /// the Python and Rust sides can't drift apart. Skipped without python3
    /// and numpy.
    fn addon_script(arg: &str, stdin: &[u8]) -> Option<Vec<u8>> {
        use std::process::{Command, Stdio};
        let script = concat!(env!("CARGO_MANIFEST_DIR"), "/blender/test_livelink.py");
        let mut child = Command::new("python3")
            .arg(script)
            .arg(arg)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        child.stdin.take()?.write_all(stdin).ok()?;
        let out = child.wait_with_output().ok()?;
        out.status.success().then_some(out.stdout)
    }

    #[test]
    fn python_addon_agrees_on_the_wire_format() {
        let Some(frame) = addon_script("--emit-mesh", &[]) else {
            eprintln!("skipping: python3 with numpy not available");
            return;
        };
        let (kind, payload) = read_frame(&mut &frame[..]).unwrap().unwrap();
        let Some(Incoming::Mesh { object, mesh }) = parse_message(kind, &payload).unwrap() else {
            panic!("not a mesh");
        };
        assert_eq!(object, "Quad");
        // 4 Blender vertices, one split by a UV seam; 2 triangles.
        assert_eq!((mesh.positions.len(), mesh.indices.len()), (5, 6));
        // Blender's +Z normal arrives as glTF +Y; UV v is flipped.
        assert!(mesh.normals.iter().all(|n| (n.y - 1.0).abs() < 1e-6));
        assert!(mesh.positions.iter().all(|p| p.y == 0.0));
        assert!(mesh.uvs.contains(&(0.0, 1.0)));

        let layers = vec![Layer::blank("l", 4, 2, [12, 34, 56, 255])];
        let mut frame = Vec::new();
        write_frame(
            &mut frame,
            KIND_TEXTURES,
            &textures_payload(layers, 0, None).unwrap(),
        )
        .unwrap();
        let out = addon_script("--decode-textures", &frame).expect("decoder ran");
        assert_eq!(
            String::from_utf8(out).unwrap().trim(),
            "4 2 0,1,2,3 12,34,56,255"
        );
    }

    #[test]
    fn end_to_end_over_localhost() {
        use std::sync::atomic::AtomicUsize;
        let wakes = Arc::new(AtomicUsize::new(0));
        let w = wakes.clone();
        let link = LiveLink::start(0, move || {
            w.fetch_add(1, Ordering::Relaxed);
        })
        .unwrap();
        let mut client = TcpStream::connect(("127.0.0.1", link.port())).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        write_frame(&mut client, KIND_HELLO, &hello()).unwrap();
        let sphere = MeshData::uv_sphere(0.5, 4, 6);
        write_frame(&mut client, KIND_MESH, &encode_mesh("Suzanne", &sphere)).unwrap();

        let mut got = Vec::new();
        for _ in 0..200 {
            got.extend(link.poll());
            if got.len() >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(matches!(got[0], Incoming::Connected { .. }), "{got:?}");
        assert!(matches!(&got[1], Incoming::Mesh { object, .. } if object == "Suzanne"));
        assert!(link.is_connected());
        assert!(wakes.load(Ordering::Relaxed) >= 2);

        // PixForge greets, then streams the maps it was given.
        let (kind, _) = read_frame(&mut client).unwrap().unwrap();
        assert_eq!(kind, KIND_HELLO);
        link.send_layers(vec![Layer::blank("l", 8, 8, [1, 2, 3, 255])], 0, None);
        let (kind, payload) = read_frame(&mut client).unwrap().unwrap();
        assert_eq!(kind, KIND_TEXTURES);
        assert_eq!(payload[8], 4);

        // Control frames go out ahead of any queued textures.
        link.request_unwrap(66.0, 0.004);
        let (kind, payload) = read_frame(&mut client).unwrap().unwrap();
        assert_eq!(kind, KIND_UNWRAP);
        assert_eq!(f32::from_le_bytes(payload[0..4].try_into().unwrap()), 66.0);
        write_frame(
            &mut client,
            KIND_UNWRAPPED,
            &encode_mesh("Suzanne", &sphere),
        )
        .unwrap();
        write_frame(&mut client, KIND_STATUS, b"done").unwrap();
        let mut got = Vec::new();
        for _ in 0..200 {
            got.extend(link.poll());
            if got.len() >= 2 {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(matches!(&got[0], Incoming::Unwrapped { object, .. } if object == "Suzanne"));
        assert!(matches!(&got[1], Incoming::Status(s) if s == "done"));

        drop(client);
        let mut ended = false;
        for _ in 0..200 {
            if link
                .poll()
                .iter()
                .any(|m| matches!(m, Incoming::Disconnected { .. }))
            {
                ended = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(ended);
        assert!(!link.is_connected());
    }
}
