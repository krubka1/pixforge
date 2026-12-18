"""End-to-end check of the add-on inside a real (headless) Blender, against a
stand-in PixForge server on localhost:

    blender -b --factory-startup --python blender/test_in_blender.py

It links a cube, sends textures, asks for a Smart UV unwrap, then sends
textures at a different size (this used to kill the link), and checks what
came back. Exits non-zero on failure. Run it before releasing an add-on.
"""

import importlib.util
import os
import socket
import struct
import sys
import threading
import time
import traceback

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "pixforge_livelink", os.path.join(HERE, "pixforge_livelink.py")
)
ll = importlib.util.module_from_spec(spec)
sys.modules["pixforge_livelink"] = ll
spec.loader.exec_module(ll)


def textures(side, value):
    maps = b"".join(bytes([k]) + bytes([value]) * (side * side * 4) for k in range(4))
    return ll.encode_frame(ll.KIND_TEXTURES, struct.pack("<IIB", side, side, 4) + maps)


def main():
    ll.register()
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    received = []  # (kind, payload)

    def serve():
        conn, _ = srv.accept()

        def read():
            while True:
                frame = ll.read_frame(conn)
                if frame is None:
                    return
                received.append(frame)

        threading.Thread(target=read, daemon=True).start()
        conn.sendall(
            ll.encode_frame(ll.KIND_HELLO, struct.pack("<I", ll.PROTOCOL) + b"PixForge test")
        )
        conn.sendall(textures(64, 128))
        time.sleep(0.3)
        conn.sendall(ll.encode_frame(ll.KIND_UNWRAP, struct.pack("<ff", 66.0, 0.004)))
        time.sleep(0.5)
        conn.sendall(textures(128, 200))
        time.sleep(0.5)
        conn.close()

    threading.Thread(target=serve, daemon=True).start()

    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.active_object
    bpy.context.scene.pixforge.port = srv.getsockname()[1]
    assert bpy.ops.pixforge.connect() == {"FINISHED"}, "connect failed"

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and ll._tick() is not None:
        bpy.context.view_layer.update()  # fire depsgraph handlers, as the UI would
        time.sleep(0.05)

    kinds = [k for k, _ in received]
    hello = next(p for k, p in received if k == ll.KIND_HELLO)
    version = ".".join(map(str, ll.bl_info["version"]))
    assert f"add-on {version}".encode() in hello, f"HELLO lacks the add-on version: {hello!r}"
    assert kinds.count(ll.KIND_MESH) == 1, (
        f"expected one MESH (the link), got {kinds.count(ll.KIND_MESH)}: texture updates "
        "must not echo the mesh back (PixForge would rebuild on each one)"
    )
    assert ll.KIND_UNWRAPPED in kinds, f"no UNWRAPPED reply: {kinds}"
    assert ll.UV_MAP_NAME in obj.data.uv_layers, "unwrap didn't add the PixForge UV map"
    assert ll.STATE.textures_received == 2, (
        f"applied {ll.STATE.textures_received} of 2 texture updates; status: {ll.STATE.status}"
    )
    base = bpy.data.images[f"PixForge {obj.name} BaseColor"]
    assert tuple(base.size) == (128, 128), f"BaseColor is {tuple(base.size)}, not resized"
    node = obj.active_material.node_tree.nodes["PixForge BaseColor"]
    assert node.image == base, "material node lost its image after the resize"
    ll.unregister()


try:
    main()
except Exception:
    traceback.print_exc()
    print("FAILED")
    sys.exit(1)
print("OK: add-on works in Blender", bpy.app.version_string)
sys.exit(0)
