# SPDX-License-Identifier: GPL-3.0-or-later
"""PixForge Live Link for Blender.

Streams the active object's mesh to PixForge while you model, and pulls the
painted textures back into a Principled BSDF as you paint. PixForge can also
ask for a Smart UV Project (its "Smart UV Unwrap" on a linked object): the
result goes into a "PixForge UV" map, so the original UV maps are kept.

Install: Edit > Preferences > Add-ons > Install from Disk, pick this file and
enable "PixForge Live Link". In PixForge choose Live Link > Start Live Link,
then press Connect in the 3D View sidebar (N) > PixForge tab.

Only 127.0.0.1 is ever contacted. The wire format is documented in PixForge's
src/livelink.rs; the protocol helpers here import without Blender so they can
be tested with plain Python and numpy.
"""

bl_info = {
    "name": "PixForge Live Link",
    "author": "PixForge",
    "version": (1, 1, 1),
    "blender": (3, 6, 0),
    "location": "3D View > Sidebar > PixForge",
    "description": "Paint the active object in PixForge and see the textures live",
    "category": "Paint",
}

import hashlib
import math
import queue
import socket
import struct
import threading
import time

import numpy as np

try:
    import bpy
    from bpy.app.handlers import persistent
except ImportError:  # outside Blender: protocol helpers only
    bpy = None

PROTOCOL = 1
DEFAULT_PORT = 9877
MAGIC = b"PXLL"

KIND_HELLO = 1
KIND_MESH = 2
KIND_IMAGE = 3
KIND_TEXTURES = 4
KIND_UNWRAP = 5
KIND_UNWRAPPED = 6
KIND_STATUS = 7

UV_MAP_NAME = "PixForge UV"

MAP_BASE_COLOR = 0
MAP_ORM = 1
MAP_NORMAL = 2
MAP_EMISSIVE = 3
MAP_NAMES = {
    MAP_BASE_COLOR: "BaseColor",
    MAP_ORM: "ORM",
    MAP_NORMAL: "Normal",
    MAP_EMISSIVE: "Emissive",
}

MAX_FRAME = 768 << 20
MAX_IMAGE_SIDE = 8192
MESH_DEBOUNCE = 0.25

# --------------------------------------------------------------- protocol


def encode_frame(kind, payload):
    return MAGIC + struct.pack("<BI", kind, len(payload)) + payload


def _name(s):
    b = s.encode("utf-8")[:256]
    # Don't cut a multi-byte character in half.
    b = b.decode("utf-8", "ignore").encode("utf-8")
    return struct.pack("<I", len(b)) + b


def encode_hello(description):
    return struct.pack("<I", PROTOCOL) + description.encode("utf-8")


def encode_mesh(name, positions, normals, uvs, indices):
    """Arrays already in PixForge space (Y up, UV origin top left)."""
    p = np.ascontiguousarray(positions, dtype="<f4").reshape(-1, 3)
    n = np.ascontiguousarray(normals, dtype="<f4").reshape(-1, 3)
    t = np.ascontiguousarray(uvs, dtype="<f4").reshape(-1, 2)
    i = np.ascontiguousarray(indices, dtype="<u4").ravel()
    if not (len(p) == len(n) == len(t)):
        raise ValueError("vertex arrays differ in length")
    return b"".join(
        [
            _name(name),
            struct.pack("<II", len(p), len(i)),
            p.tobytes(),
            n.tobytes(),
            t.tobytes(),
            i.tobytes(),
        ]
    )


def encode_image(name, width, height, rgba_top_down):
    data = np.ascontiguousarray(rgba_top_down, dtype=np.uint8).tobytes()
    if len(data) != width * height * 4:
        raise ValueError("image size mismatch")
    return _name(name) + struct.pack("<II", width, height) + data


def decode_textures(payload):
    """TEXTURES payload -> (width, height, {kind: rgba bytes top-down})."""
    if len(payload) < 9:
        raise ValueError("truncated textures frame")
    w, h, count = struct.unpack_from("<IIB", payload, 0)
    if not (0 < w <= MAX_IMAGE_SIDE and 0 < h <= MAX_IMAGE_SIDE):
        raise ValueError("bad texture size")
    size = w * h * 4
    if len(payload) != 9 + count * (1 + size):
        raise ValueError("textures payload size mismatch")
    maps = {}
    pos = 9
    for _ in range(count):
        kind = payload[pos]
        maps[kind] = payload[pos + 1 : pos + 1 + size]
        pos += 1 + size
    return w, h, maps


def decode_unwrap(payload):
    """UNWRAP payload -> (angle limit in degrees, island margin in UV units)."""
    if len(payload) != 8:
        raise ValueError("bad unwrap request")
    angle, margin = struct.unpack("<ff", payload)
    if not (math.isfinite(angle) and math.isfinite(margin)):
        raise ValueError("bad unwrap request")
    return min(max(angle, 1.0), 89.0), min(max(margin, 0.0), 0.1)


def encode_status(text):
    return text.encode("utf-8")[:512]


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), 1 << 20))
        if not chunk:
            return None
        buf += chunk
    return bytes(buf)


def read_frame(sock):
    """One frame from a socket, or None at end of stream."""
    header = _recv_exact(sock, 9)
    if header is None:
        return None
    if header[:4] != MAGIC:
        raise ValueError("not a PixForge live-link stream")
    kind, length = struct.unpack_from("<BI", header, 4)
    if length > MAX_FRAME:
        raise ValueError("frame too large")
    payload = _recv_exact(sock, length)
    if payload is None:
        raise ValueError("connection closed mid-frame")
    return kind, payload


def to_pixforge_space(co, normals, uvs):
    """Blender (Z up, UV origin bottom left) -> glTF (Y up, top left)."""
    co = np.asarray(co, dtype=np.float32).reshape(-1, 3)
    normals = np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    uvs = np.asarray(uvs, dtype=np.float32).reshape(-1, 2)
    p = np.stack([co[:, 0], co[:, 2], -co[:, 1]], axis=1)
    n = np.stack([normals[:, 0], normals[:, 2], -normals[:, 1]], axis=1)
    t = np.stack([uvs[:, 0], 1.0 - uvs[:, 1]], axis=1)
    return p, n, t


def weld_corners(corner_vertex, corner_normals, corner_uvs, vertex_co, triangles):
    """Per-corner mesh data -> shared vertices.

    Corners that share a vertex, UV and normal become one vertex, so UV seams
    and hard edges split exactly where they should and nowhere else.
    Returns (positions, normals, uvs, indices), still in Blender space.
    """
    cv = np.asarray(corner_vertex, dtype=np.int64).ravel()
    cn = np.asarray(corner_normals, dtype=np.float32).reshape(-1, 3)
    cu = np.asarray(corner_uvs, dtype=np.float32).reshape(-1, 2)
    keys = np.column_stack(
        [
            cv,
            np.round(cu * (1 << 20)).astype(np.int64),
            np.round(cn * (1 << 15)).astype(np.int64),
        ]
    )
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    co = np.asarray(vertex_co, dtype=np.float32).reshape(-1, 3)
    tris = np.asarray(triangles, dtype=np.int64).ravel()
    return co[cv[first]], cn[first], cu[first], inverse[tris].astype(np.uint32)


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


# --------------------------------------------------------------- connection


class Link:
    """A socket to PixForge with a reader and a writer thread. Everything
    bpy-related stays on Blender's main thread (the timer below)."""

    def __init__(self, port):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=3)
        self.sock.settimeout(None)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.inbox = queue.Queue()
        self.outbox = queue.Queue()
        self.alive = True
        self.error = None
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._writer, daemon=True).start()

    def _reader(self):
        try:
            while True:
                frame = read_frame(self.sock)
                if frame is None:
                    break
                self.inbox.put(frame)
        except (OSError, ValueError) as e:
            if self.alive:
                self.error = str(e)
        finally:
            self.alive = False
            self.outbox.put(None)

    def _writer(self):
        try:
            while True:
                data = self.outbox.get()
                if data is None or not self.alive:
                    break
                self.sock.sendall(data)
        except OSError as e:
            self.error = str(e)
            self.alive = False

    def send(self, kind, payload):
        self.outbox.put(encode_frame(kind, payload))

    def close(self):
        self.alive = False
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
        self.outbox.put(None)


# --------------------------------------------------------------- Blender

if bpy is not None:

    class _State:
        link = None
        object_name = None
        server = None
        status = "Not connected"
        mesh_dirty_at = None
        textures_received = 0
        # Digest of the last MESH sent: an update that changes nothing
        # PixForge sees (or repeats an UNWRAPPED reply) isn't sent again.
        last_mesh = None

    STATE = _State()

    def _redraw():
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    area.tag_redraw()

    def _set_status(text):
        if STATE.status != text:
            STATE.status = text
            _redraw()

    def extract_mesh(obj):
        """The evaluated mesh (modifiers applied), in object space."""
        depsgraph = bpy.context.evaluated_depsgraph_get()
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        try:
            if not me.uv_layers:
                raise ValueError(f"{obj.name} has no UV map — unwrap it first")
            me.calc_loop_triangles()
            nv, nl, nt = len(me.vertices), len(me.loops), len(me.loop_triangles)
            if nt == 0:
                raise ValueError(f"{obj.name} has no faces")
            co = np.empty(nv * 3, np.float32)
            me.vertices.foreach_get("co", co)
            corner_vertex = np.empty(nl, np.int32)
            me.loops.foreach_get("vertex_index", corner_vertex)
            normals = np.empty(nl * 3, np.float32)
            if hasattr(me, "corner_normals"):  # Blender 4.1+
                me.corner_normals.foreach_get("vector", normals)
            else:
                me.calc_normals_split()
                me.loops.foreach_get("normal", normals)
            uvs = np.empty(nl * 2, np.float32)
            me.uv_layers.active.data.foreach_get("uv", uvs)
            tris = np.empty(nt * 3, np.int32)
            me.loop_triangles.foreach_get("loops", tris)
        finally:
            eval_obj.to_mesh_clear()
        p, n, t, idx = weld_corners(corner_vertex, normals, uvs, co, tris)
        p, n, t = to_pixforge_space(p, n, t)
        return p, n, t, idx

    def base_color_image(obj):
        """The image feeding the active material's Principled Base Color."""
        mat = obj.active_material
        if not mat or not mat.node_tree:
            return None
        for node in mat.node_tree.nodes:
            if node.type != "BSDF_PRINCIPLED":
                continue
            inp = node.inputs.get("Base Color")
            if inp is None or not inp.is_linked:
                continue
            src = inp.links[0].from_node
            if src.type == "TEX_IMAGE" and src.image is not None and src.image.size[0] > 0:
                return src.image
        return None

    def image_rgba_top_down(img):
        w, h = img.size
        if not (0 < w <= MAX_IMAGE_SIDE and 0 < h <= MAX_IMAGE_SIDE):
            return None
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)[::-1]
        if img.is_float and img.colorspace_settings.name not in ("Non-Color", "Raw"):
            px = px.copy()
            px[..., :3] = linear_to_srgb(px[..., :3])
        return w, h, np.clip(px * 255.0 + 0.5, 0, 255).astype(np.uint8)

    def send_mesh():
        obj = bpy.data.objects.get(STATE.object_name or "")
        if obj is None or STATE.link is None:
            return
        try:
            p, n, t, idx = extract_mesh(obj)
        except ValueError as e:
            _set_status(str(e))
            return
        payload = encode_mesh(obj.name, p, n, t, idx)
        digest = hashlib.blake2b(payload, digest_size=16).digest()
        if digest == STATE.last_mesh:
            return
        STATE.last_mesh = digest
        STATE.link.send(KIND_MESH, payload)
        _set_status(f"Linked: {obj.name} ({len(idx) // 3:,} triangles)")

    def _view3d_override():
        """Window/area/region of a 3D view, for operators run from a timer."""
        wm = bpy.context.window_manager
        for window in wm.windows if wm else ():
            for area in window.screen.areas:
                if area.type == "VIEW_3D":
                    for region in area.regions:
                        if region.type == "WINDOW":
                            return {"window": window, "area": area, "region": region}
        return {}

    def smart_unwrap_object(obj, angle_deg, margin):
        """Smart UV Project `obj` into the "PixForge UV" map and make it the
        active and render map. Selection, active object, mode and hidden
        faces are restored afterwards."""
        me = obj.data
        uv = me.uv_layers.get(UV_MAP_NAME)
        if uv is None:
            uv = me.uv_layers.new(name=UV_MAP_NAME)
            if uv is None:
                raise RuntimeError("the mesh already has the maximum number of UV maps")
        me.uv_layers.active = uv
        uv.active_render = True

        ctx = bpy.context
        view_layer = ctx.view_layer
        prev_active = view_layer.objects.active
        prev_selected = list(ctx.selected_objects)
        prev_mode = prev_active.mode if prev_active is not None else "OBJECT"
        with ctx.temp_override(**_view3d_override()):
            if prev_mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
            hidden = {}
            for name, coll in (("v", me.vertices), ("e", me.edges), ("f", me.polygons)):
                flags = np.empty(len(coll), dtype=bool)
                coll.foreach_get("hide", flags)
                hidden[name] = flags
            for o in prev_selected:
                o.select_set(False)
            obj.select_set(True)
            view_layer.objects.active = obj
            try:
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.reveal(select=False)
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.uv.smart_project(
                    angle_limit=math.radians(angle_deg),
                    island_margin=margin,
                    area_weight=0.0,
                    correct_aspect=True,
                    scale_to_bounds=False,
                )
            finally:
                bpy.ops.object.mode_set(mode="OBJECT")
                for name, coll in (("v", me.vertices), ("e", me.edges), ("f", me.polygons)):
                    coll.foreach_set("hide", hidden[name])
                me.update()
                obj.select_set(False)
                for o in prev_selected:
                    try:
                        o.select_set(True)
                    except ReferenceError:
                        pass
                view_layer.objects.active = prev_active
                if prev_active is not None and prev_mode != "OBJECT":
                    try:
                        bpy.ops.object.mode_set(mode=prev_mode)
                    except RuntimeError:
                        pass

    def handle_unwrap(payload):
        obj = bpy.data.objects.get(STATE.object_name or "")
        link = STATE.link
        if obj is None or link is None:
            return
        try:
            angle, margin = decode_unwrap(payload)
            smart_unwrap_object(obj, angle, margin)
            bpy.context.view_layer.update()
            p, n, t, idx = extract_mesh(obj)
        except (ValueError, RuntimeError) as e:
            link.send(KIND_STATUS, encode_status(f"Smart UV Project failed: {e}"))
            return
        reply = encode_mesh(obj.name, p, n, t, idx)
        STATE.last_mesh = hashlib.blake2b(reply, digest_size=16).digest()
        STATE.mesh_dirty_at = None
        link.send(KIND_UNWRAPPED, reply)
        _set_status(f"Unwrapped {obj.name} into \"{UV_MAP_NAME}\"")

    def _image_named(name, w, h, color):
        img = bpy.data.images.get(name)
        if img is not None and img.is_float:
            bpy.data.images.remove(img)
            img = None
        if img is not None and (
            tuple(img.size) != (w, h) or len(img.pixels) != w * h * 4
        ):
            # Image.scale() doesn't resize a generated image's buffer, so a
            # resolution change gets a fresh image; user_remap keeps every
            # node (ours or the user's) pointing at it.
            fresh = bpy.data.images.new(name + ".resize", w, h, alpha=True)
            img.user_remap(fresh)
            bpy.data.images.remove(img)
            fresh.name = name
            img = fresh
        if img is None:
            img = bpy.data.images.new(name, w, h, alpha=True)
        img.colorspace_settings.name = "sRGB" if color else "Non-Color"
        return img

    def apply_textures(payload):
        obj = bpy.data.objects.get(STATE.object_name or "")
        if obj is None:
            return
        w, h, maps = decode_textures(payload)
        images = {}
        for kind, data in maps.items():
            if kind not in MAP_NAMES:
                continue
            color = kind in (MAP_BASE_COLOR, MAP_EMISSIVE)
            img = _image_named(f"PixForge {obj.name} {MAP_NAMES[kind]}", w, h, color)
            arr = np.frombuffer(data, np.uint8).reshape(h, w, 4)[::-1]
            img.pixels.foreach_set((arr.astype(np.float32) * (1.0 / 255.0)).ravel())
            img.update()
            images[kind] = img
        STATE.textures_received += 1
        if bpy.context.scene.pixforge.assign_material:
            ensure_material(obj, images)
        _redraw()

    def ensure_material(obj, images):
        """A Principled BSDF wired to the PixForge maps. Built once; later
        updates only swap pixels, so EEVEE never recompiles the shader."""
        name = f"PixForge {obj.name}"
        mat = bpy.data.materials.get(name)
        if mat is None:
            mat = bpy.data.materials.new(name)
        if obj.data.materials:
            if obj.material_slots[0].material is not mat:
                old = obj.material_slots[0].material
                if old is not None:
                    old.use_fake_user = True  # keep the user's material
                obj.material_slots[0].material = mat
        else:
            obj.data.materials.append(mat)

        if bpy.app.version < (5, 0, 0):  # always on (and deprecated) in 5.0+
            mat.use_nodes = True
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        built = nodes.get("PixForge BaseColor") is not None
        if not built:
            nodes.clear()
            out = nodes.new("ShaderNodeOutputMaterial")
            out.location = (600, 0)
            bsdf = nodes.new("ShaderNodeBsdfPrincipled")
            bsdf.name = "PixForge BSDF"
            bsdf.location = (250, 0)
            links.new(bsdf.outputs[0], out.inputs["Surface"])

            def tex(kind, y):
                node = nodes.new("ShaderNodeTexImage")
                node.name = node.label = f"PixForge {MAP_NAMES[kind]}"
                node.location = (-500, y)
                return node

            base = tex(MAP_BASE_COLOR, 300)
            links.new(base.outputs["Color"], bsdf.inputs["Base Color"])
            links.new(base.outputs["Alpha"], bsdf.inputs["Alpha"])

            orm = tex(MAP_ORM, 0)
            if hasattr(bpy.types, "ShaderNodeSeparateColor"):
                split = nodes.new("ShaderNodeSeparateColor")
            else:
                split = nodes.new("ShaderNodeSeparateRGB")
            split.location = (-200, 0)
            links.new(orm.outputs["Color"], split.inputs[0])
            links.new(split.outputs[1], bsdf.inputs["Roughness"])
            links.new(split.outputs[2], bsdf.inputs["Metallic"])

            normal = tex(MAP_NORMAL, -300)
            nmap = nodes.new("ShaderNodeNormalMap")
            nmap.location = (-200, -300)
            links.new(normal.outputs["Color"], nmap.inputs["Color"])
            links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

            emissive = tex(MAP_EMISSIVE, -600)
            emission = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
            links.new(emissive.outputs["Color"], emission)
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 1.0
            if bpy.app.version < (4, 2, 0):
                mat.blend_method = "HASHED"

        for kind, img in images.items():
            node = nodes.get(f"PixForge {MAP_NAMES[kind]}")
            if node is not None and node.image is not img:
                node.image = img

    def _tick():
        """Main-thread pump. An exception escaping a timer makes Blender drop
        it, which would leave the link silently dead, so nothing escapes."""
        try:
            return _pump()
        except Exception as e:  # noqa: BLE001 - keep the timer alive
            import traceback

            traceback.print_exc()
            _set_status(f"Live link error: {e}")
            return 0.25 if STATE.link is not None else None

    def _pump():
        """Apply what arrived, send debounced geometry."""
        link = STATE.link
        if link is None:
            return None
        latest_textures = None
        while True:
            try:
                frame = link.inbox.get_nowait()
            except queue.Empty:
                break
            if frame is None:
                break
            kind, payload = frame
            if kind == KIND_HELLO and len(payload) >= 4:
                (protocol,) = struct.unpack_from("<I", payload)
                STATE.server = payload[4:].decode("utf-8", "replace")
                if protocol != PROTOCOL:
                    _set_status(f"{STATE.server} speaks protocol {protocol}; update the add-on")
            elif kind == KIND_TEXTURES:
                latest_textures = payload  # only the newest matters
            elif kind == KIND_UNWRAP:
                handle_unwrap(payload)
        if latest_textures is not None:
            try:
                apply_textures(latest_textures)
            except (ValueError, RuntimeError, TypeError) as e:
                _set_status(f"Bad textures from PixForge: {e}")

        if not link.alive:
            reason = link.error or "PixForge closed the link"
            disconnect()
            _set_status(f"Disconnected: {reason}")
            return None
        if STATE.mesh_dirty_at and time.monotonic() - STATE.mesh_dirty_at > MESH_DEBOUNCE:
            STATE.mesh_dirty_at = None
            send_mesh()
        return 0.05

    @persistent
    def _on_depsgraph(scene, depsgraph):
        if STATE.link is None or not STATE.object_name:
            return
        obj = bpy.data.objects.get(STATE.object_name)
        if obj is None:
            return
        for update in depsgraph.updates:
            target = update.id.original
            if update.is_updated_geometry and (target == obj or target == obj.data):
                STATE.mesh_dirty_at = time.monotonic()
                return

    @persistent
    def _on_save(*_args):
        # Generated images are lost on save unless packed.
        for img in bpy.data.images:
            if img.name.startswith("PixForge ") and img.is_dirty:
                img.pack()

    def disconnect():
        if STATE.link is not None:
            STATE.link.close()
        STATE.link = None
        STATE.server = None
        STATE.mesh_dirty_at = None
        if bpy.app.timers.is_registered(_tick):
            bpy.app.timers.unregister(_tick)
        _redraw()

    def link_object(obj, props):
        STATE.object_name = obj.name
        STATE.last_mesh = None
        if props.send_base_color:
            img = base_color_image(obj)
            got = image_rgba_top_down(img) if img is not None else None
            if got is not None:
                w, h, rgba = got
                STATE.link.send(KIND_IMAGE, encode_image(obj.name, w, h, rgba))
        send_mesh()

    class PIXFORGE_OT_connect(bpy.types.Operator):
        """Link the active object to PixForge (start the live link in PixForge first)"""

        bl_idname = "pixforge.connect"
        bl_label = "Connect & Link Active"

        @classmethod
        def poll(cls, context):
            obj = context.active_object
            return obj is not None and obj.type == "MESH"

        def execute(self, context):
            props = context.scene.pixforge
            obj = context.active_object
            if not obj.data.uv_layers:
                try:
                    smart_unwrap_object(obj, 66.0, 0.004)
                except RuntimeError as e:
                    self.report({"ERROR"}, f"{obj.name} has no UV map and unwrapping failed: {e}")
                    return {"CANCELLED"}
                self.report({"INFO"}, f"{obj.name} had no UV map; unwrapped it into \"{UV_MAP_NAME}\"")
            if STATE.link is None or not STATE.link.alive:
                try:
                    STATE.link = Link(props.port)
                except OSError as e:
                    self.report(
                        {"ERROR"},
                        f"PixForge isn't listening on port {props.port} "
                        f"(Live Link > Start Live Link): {e}",
                    )
                    return {"CANCELLED"}
                STATE.link.send(
                    KIND_HELLO,
                    encode_hello(
                        f"Blender {bpy.app.version_string} · add-on "
                        + ".".join(map(str, bl_info["version"]))
                    ),
                )
                if not bpy.app.timers.is_registered(_tick):
                    bpy.app.timers.register(_tick, first_interval=0.05)
            link_object(obj, props)
            return {"FINISHED"}

    class PIXFORGE_OT_disconnect(bpy.types.Operator):
        """Close the live link"""

        bl_idname = "pixforge.disconnect"
        bl_label = "Disconnect"

        def execute(self, context):
            disconnect()
            _set_status("Not connected")
            return {"FINISHED"}

    class PIXFORGE_OT_pack(bpy.types.Operator):
        """Pack the PixForge textures into the .blend (also done on save)"""

        bl_idname = "pixforge.pack"
        bl_label = "Pack Textures"

        def execute(self, context):
            n = 0
            for img in bpy.data.images:
                if img.name.startswith("PixForge "):
                    img.pack()
                    n += 1
            self.report({"INFO"}, f"Packed {n} images")
            return {"FINISHED"}

    class PixForgeProps(bpy.types.PropertyGroup):
        port: bpy.props.IntProperty(
            name="Port", default=DEFAULT_PORT, min=1024, max=65535
        )
        assign_material: bpy.props.BoolProperty(
            name="Assign Material",
            description="Put a PixForge material wired to the painted maps in the "
            "object's first slot (the previous material is kept with a fake user)",
            default=True,
        )
        send_base_color: bpy.props.BoolProperty(
            name="Send Base Color",
            description="Start PixForge's first layer from the image on the "
            "material's Base Color",
            default=True,
        )

    class PIXFORGE_PT_panel(bpy.types.Panel):
        bl_space_type = "VIEW_3D"
        bl_region_type = "UI"
        bl_category = "PixForge"
        bl_label = "PixForge Live Link"

        def draw(self, context):
            props = context.scene.pixforge
            col = self.layout.column()
            connected = STATE.link is not None and STATE.link.alive
            col.label(
                text=STATE.status if connected or STATE.status else "Not connected",
                icon="LINKED" if connected else "UNLINKED",
            )
            if connected and STATE.server:
                col.label(text=f"{STATE.server} · {STATE.textures_received} updates")
            col.prop(props, "port")
            col.prop(props, "assign_material")
            col.prop(props, "send_base_color")
            row = col.row(align=True)
            row.operator(
                PIXFORGE_OT_connect.bl_idname,
                text="Link Active Object" if connected else "Connect",
                icon="LINKED",
            )
            if connected:
                row.operator(PIXFORGE_OT_disconnect.bl_idname, text="", icon="X")
            col.operator(PIXFORGE_OT_pack.bl_idname, icon="PACKAGE")

    CLASSES = (
        PixForgeProps,
        PIXFORGE_OT_connect,
        PIXFORGE_OT_disconnect,
        PIXFORGE_OT_pack,
        PIXFORGE_PT_panel,
    )

    def register():
        for cls in CLASSES:
            bpy.utils.register_class(cls)
        bpy.types.Scene.pixforge = bpy.props.PointerProperty(type=PixForgeProps)
        bpy.app.handlers.depsgraph_update_post.append(_on_depsgraph)
        bpy.app.handlers.save_pre.append(_on_save)

    def unregister():
        disconnect()
        for h, fn in (
            (bpy.app.handlers.depsgraph_update_post, _on_depsgraph),
            (bpy.app.handlers.save_pre, _on_save),
        ):
            if fn in h:
                h.remove(fn)
        del bpy.types.Scene.pixforge
        for cls in reversed(CLASSES):
            bpy.utils.unregister_class(cls)
