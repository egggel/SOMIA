"""Browse server-side TIFFs and prepare a project without uploading a copy."""
import hashlib
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch
from urllib.parse import quote

import numpy as np
import tifffile
from PIL import Image

from calibration_lab import __main__ as app


class ServerFilesTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        (self.folder/'subfolder').mkdir()
        (self.folder/'notes.txt').write_text('not a TIFF')
        (self.folder/'.hidden.tiff').touch()
        self.source = self.folder/'Plane 37.tiff'
        movie = np.random.default_rng(42).integers(100, 400, (4, 128, 160), dtype=np.uint16)
        tifffile.imwrite(self.source, movie, photometric='minisblack')
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), app.Handler)
        self.server.browse_directory = self.folder
        self.server.jobs = {}
        self.server.lock = threading.Lock()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)

    def close_server(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def request(self, route, body=None):
        connection = HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
        try:
            data = None if body is None else json.dumps(body)
            connection.request('GET' if body is None else 'POST', route, data)
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        finally:
            connection.close()

    def test_browser_lists_only_visible_folders_and_tiffs(self):
        code, listing = self.request('/files')
        self.assertEqual(code, 200)
        self.assertEqual(listing['path'], str(self.folder))
        self.assertEqual([entry['name'] for entry in listing['entries']], ['subfolder', 'Plane 37.tiff'])
        self.assertTrue(listing['entries'][0]['directory'])
        self.assertFalse(listing['entries'][1]['directory'])
        self.assertEqual(listing['parent'], str(self.folder.parent))

    def test_tiff_path_selects_its_file_in_the_parent_folder(self):
        code, listing = self.request('/files?path='+quote(str(self.source), safe=''))
        self.assertEqual(code, 200)
        self.assertEqual(listing['selected'], str(self.source))
        self.assertEqual(listing['path'], str(self.folder))

    def test_invalid_paths_return_readable_errors(self):
        for path in (self.folder/'missing', self.folder/'notes.txt'):
            with self.subTest(path=path):
                code, value = self.request('/files?path='+quote(str(path), safe=''))
                self.assertEqual(code, 400)
                self.assertIn('error', value)

    def test_prepare_reads_the_original_tiff_and_keeps_it_unchanged(self):
        digest = hashlib.sha256(self.source.read_bytes()).hexdigest()
        output = self.folder/'projects'
        with patch.object(app, 'OUTPUT', output):
            code, result = self.request('/prepare', {'path': str(self.source)})
            self.assertEqual(code, 202)
            deadline = time.monotonic()+15
            while time.monotonic() < deadline:
                _, state = self.request('/jobs/'+result['job']+'/status')
                if state['stage'] != 'preparing':
                    break
                time.sleep(.05)
            self.assertEqual(state['stage'], 'ready', state)
            project = output/result['job']
            metadata = json.loads((project/'source.json').read_text())
            self.assertEqual(metadata['source'], str(self.source))
            self.assertEqual(metadata['frame_count'], 4)
            self.assertTrue((project/'reference.png').is_file())
            self.assertFalse(list(project.glob('upload*')))
            code, suggested = self.request('/jobs/'+result['job']+'/center-crops')
            self.assertEqual(code, 200)
            self.assertIsInstance(suggested['crops'], list)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), digest)

    def test_center_reference_has_a_fallback_and_keeps_the_calibration_image(self):
        token = 'a'*32
        self.server.jobs[token] = dict(stage='ready')
        project = self.folder/token
        project.mkdir()
        reference = project/'reference.png'
        Image.new('L', (8, 8), 50).save(reference)
        original = reference.read_bytes()

        def image_request(name):
            connection = HTTPConnection('127.0.0.1', self.server.server_port, timeout=5)
            try:
                connection.request('GET', '/jobs/'+token+'/'+name)
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                return response.read()
            finally:
                connection.close()

        with patch.object(app, 'OUTPUT', self.folder):
            self.assertEqual(image_request('center-reference.png'), original)
            alternate = project/'center-reference.png'
            Image.new('L', (8, 8), 200).save(alternate)
            self.assertEqual(image_request('center-reference.png'), alternate.read_bytes())
            self.assertEqual(image_request('reference.png'), original)
