"""Local response fixtures. No GPU, proxy service or external requests."""
import json
import threading
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from vllm_stall_bench import measure_sse_request, summarize_phase, validate_url


class Fixture(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        mode = data['prompt']
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Transfer-Encoding', 'chunked')
        enc = None
        if 'gzip' in mode:
            self.send_header('Content-Encoding', 'gzip')
            enc = zlib.compressobj(wbits=31)
        self.end_headers()

        def send(chunk):
            for part in (chunk[:1], chunk[1:5], chunk[5:]):
                if part:
                    self.wfile.write(b'%X\r\n' % len(part) + part + b'\r\n')
            self.wfile.flush()

        try:
            for i in range(3):
                obj = {'choices': [{'text': 'sample'}]}
                if i == 2:
                    obj['usage'] = {'completion_tokens': 3}
                s = b'data: ' + json.dumps(obj).encode() + b'\n\n'
                send(enc.compress(s) + enc.flush(zlib.Z_SYNC_FLUSH) if enc else s)
                if i == 0 and mode == 'gzip':
                    # The client must parse this frame without waiting for the next one.
                    if not self.server.first_seen.wait(2):
                        self.server.blocked = True
            tail = b'' if mode == 'missing' else b'data: [DONE]\n\n'
            if enc:
                tail = enc.compress(tail) + enc.flush()
            if mode == 'truncated-gzip':
                tail = tail[:-6]
            send(tail)
            self.wfile.write(b'0\r\n\r\n')
        except (BrokenPipeError, ConnectionResetError):
            pass


class Transport(unittest.TestCase):
    def probe(self, mode):
        from unittest.mock import patch
        original = json.loads
        with ThreadingHTTPServer(('127.0.0.1', 0), Fixture) as srv:
            srv.first_seen = threading.Event()
            srv.blocked = False
            t = threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True)
            t.start()

            def observe(data, *a, **kw):
                value = original(data, *a, **kw)
                if 'choices' in value:
                    srv.first_seen.set()
                return value

            try:
                with patch('vllm_stall_bench.json.loads', side_effect=observe):
                    sample, trace = measure_sse_request(
                        'http://127.0.0.1:%s/v1/completions' % srv.server_port,
                        {'prompt': mode}, 'fixture', 1, timeout_s=6)
            finally:
                srv.shutdown()
                t.join()
            self.assertFalse(srv.blocked)
            return sample, trace

    def test_chunked_and_gzip(self):
        for mode in ['plain', 'gzip']:
            with self.subTest(mode=mode):
                row, trace = self.probe(mode)
                self.assertEqual(row.error, '')
                self.assertEqual(row.completion_tokens, 3)
                self.assertEqual(sum(x[2] for x in trace), 3)

    def test_incomplete_responses(self):
        for mode in ['missing', 'truncated-gzip']:
            with self.subTest(mode=mode):
                row, _ = self.probe(mode)
                self.assertTrue(row.error)
                self.assertEqual(summarize_phase([row])['ok_requests'], 0)

    def test_reject_external_targets(self):
        for url in ['https://example.org/metrics', 'http://127.0.0.1/metrics?x=1']:
            with self.assertRaises(ValueError):
                validate_url(url)


if __name__ == '__main__':
    unittest.main()
