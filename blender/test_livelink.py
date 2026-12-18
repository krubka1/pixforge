"""Tests for the add-on's protocol helpers, run with plain Python + numpy:

    python3 blender/test_livelink.py

`--emit-mesh` writes a MESH frame to stdout and `--decode-textures` reads a
TEXTURES frame from stdin; PixForge's Rust tests use both to check that the
two sides agree on the wire format.
"""

import importlib.util
import io
import os
import struct
import sys
import unittest

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "pixforge_livelink", os.path.join(_here, "pixforge_livelink.py")
)
ll = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ll)


def quad_corners():
    """A Blender-style quad split into two triangles: 4 vertices, 6 corners
    in 2 faces sharing an edge, one UV seam on vertex 0."""
    co = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
    corner_vertex = np.array([0, 1, 2, 0, 2, 3])
    up = np.tile([0.0, 0.0, 1.0], (6, 1))
    uvs = np.array(
        [[0, 0], [1, 0], [1, 1], [0.5, 0], [1, 1], [0, 1]], np.float32
    )  # corner 3 puts vertex 0 elsewhere in UV: a seam
    tris = np.array([0, 1, 2, 3, 4, 5])
    return corner_vertex, up, uvs, co, tris


class Protocol(unittest.TestCase):
    def test_weld_merges_shared_corners_and_splits_seams(self):
        p, n, t, idx = ll.weld_corners(*quad_corners())
        # Vertex 2 is shared (same UV + normal); vertex 0 is split by the seam.
        self.assertEqual(len(p), 5)
        self.assertEqual(len(idx), 6)
        self.assertEqual(idx[2], idx[4])
        self.assertNotEqual(idx[0], idx[3])
        np.testing.assert_allclose(p[idx], quad_corners()[3][quad_corners()[0]])

    def test_space_conversion_is_a_rotation_and_flips_v(self):
        p, n, t = ll.to_pixforge_space([[1, 2, 3]], [[0, 0, 1]], [[0.25, 0.1]])
        np.testing.assert_allclose(p, [[1, 3, -2]])
        np.testing.assert_allclose(n, [[0, 1, 0]])  # Blender up -> glTF up
        np.testing.assert_allclose(t, [[0.25, 0.9]], rtol=1e-6)

    def test_frames_round_trip(self):
        payload = ll.encode_hello("Blender test")
        frame = ll.encode_frame(ll.KIND_HELLO, payload)

        class Sock:
            def __init__(self, data):
                self.buf = io.BytesIO(data)

            def recv(self, n):
                return self.buf.read(n)

        s = Sock(frame)
        self.assertEqual(ll.read_frame(s), (ll.KIND_HELLO, payload))
        self.assertIsNone(ll.read_frame(s))
        with self.assertRaises(ValueError):
            ll.read_frame(Sock(b"GET / HTTP/1.1\r\n"))

    def test_textures_decode_and_reject_bad_sizes(self):
        w, h = 2, 1
        body = struct.pack("<IIB", w, h, 2) + bytes([0]) + bytes(8) + bytes([2]) + bytes(8)
        dw, dh, maps = ll.decode_textures(body)
        self.assertEqual((dw, dh, sorted(maps)), (2, 1, [0, 2]))
        with self.assertRaises(ValueError):
            ll.decode_textures(body[:-1])
        with self.assertRaises(ValueError):
            ll.decode_textures(struct.pack("<IIB", 0, 1, 0))

    def test_names_are_capped_on_a_character_boundary(self):
        enc = ll._name("é" * 300)
        (n,) = struct.unpack_from("<I", enc)
        self.assertLessEqual(n, 256)
        enc[4:].decode("utf-8")  # still valid UTF-8

    def test_unwrap_requests_decode_and_clamp(self):
        angle, margin = ll.decode_unwrap(struct.pack("<ff", 66.0, 0.004))
        self.assertAlmostEqual(angle, 66.0, places=4)
        self.assertAlmostEqual(margin, 0.004, places=6)
        self.assertEqual(ll.decode_unwrap(struct.pack("<ff", 500.0, -1.0)), (89.0, 0.0))
        with self.assertRaises(ValueError):
            ll.decode_unwrap(struct.pack("<ff", float("nan"), 0.0))
        with self.assertRaises(ValueError):
            ll.decode_unwrap(b"\0" * 4)
        self.assertEqual(len(ll.encode_status("é" * 600)), 512)

    def test_srgb_endpoints(self):
        np.testing.assert_allclose(ll.linear_to_srgb(np.array([0.0, 1.0])), [0.0, 1.0])


def emit_mesh():
    p, n, t, idx = ll.weld_corners(*quad_corners())
    p, n, t = ll.to_pixforge_space(p, n, t)
    frame = ll.encode_frame(ll.KIND_MESH, ll.encode_mesh("Quad", p, n, t, idx))
    sys.stdout.buffer.write(frame)


def decode_textures_from_stdin():
    data = sys.stdin.buffer.read()
    kind, length = struct.unpack_from("<BI", data, 4)
    assert data[:4] == ll.MAGIC and kind == ll.KIND_TEXTURES
    w, h, maps = ll.decode_textures(data[9 : 9 + length])
    base = np.frombuffer(maps[ll.MAP_BASE_COLOR], np.uint8).reshape(h, w, 4)
    print(w, h, ",".join(str(k) for k in sorted(maps)), ",".join(map(str, base[0, 0])))


if __name__ == "__main__":
    if "--emit-mesh" in sys.argv:
        emit_mesh()
    elif "--decode-textures" in sys.argv:
        decode_textures_from_stdin()
    else:
        unittest.main()
