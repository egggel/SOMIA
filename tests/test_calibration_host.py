"""Local IDE forwarding must work without accepting foreign web origins."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import threading
import unittest

from calibration_lab.__main__ import Handler


class CalibrationHostTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.jobs = {}
        self.server.lock = threading.Lock()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)

    def close_server(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def request(self, host, origin=None):
        headers = {'Host': host}
        if origin is not None:
            headers['Origin'] = origin
        connection = HTTPConnection('127.0.0.1', self.server.server_port, timeout=3)
        try:
            connection.request('GET', '/projects', headers=headers)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def test_loopback_names_load_the_startup_api(self):
        for name in ('127.0.0.1', 'localhost', '[::1]'):
            host = f'{name}:{self.server.server_port}'
            for origin in (None, 'http://'+host):
                with self.subTest(host=host, origin=origin):
                    self.assertEqual(self.request(host, origin), (200, b'[]'))

    def test_foreign_hosts_are_rejected(self):
        for host in (f'example.com:{self.server.server_port}',
                     f'localhost.evil.test:{self.server.server_port}', 'localhost:0',
                     'localhost:65536', 'localhost:8767@evil.test', 'localhost:8767/other'):
            with self.subTest(host=host):
                self.assertEqual(self.request(host)[0], 403)

    def test_forwarded_local_port_loads_the_startup_api(self):
        port = self.server.server_port % 65535 + 1
        for name in ('127.0.0.1', 'localhost', '[::1]'):
            host = f'{name}:{port}'
            with self.subTest(host=host):
                self.assertEqual(self.request(host, 'http://'+host), (200, b'[]'))

    def test_foreign_origins_are_rejected(self):
        host = f'localhost:{self.server.server_port}'
        for origin in ('https://example.com', f'http://127.0.0.1:{self.server.server_port}', 'null'):
            with self.subTest(origin=origin):
                self.assertEqual(self.request(host, origin)[0], 403)
