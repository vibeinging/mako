"""Local acceptance fixture only. Never calls a real model provider."""
import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, *_):
        pass
    def do_GET(self):
        if self.headers.get('Authorization') != 'Bearer local-test-only':
            data = json.dumps({'error': {'message': 'Expected test credential'}}).encode()
            self.send_response(401)
        else:
            data = json.dumps({'object': 'list', 'data': [
                {'id': 'deepseek-local-fixture', 'name': 'DeepSeek · 本地模拟'},
                {'id': 'qwen-local-fixture', 'name': 'Qwen · 本地模拟'},
                {'id': 'other-local-fixture', 'name': 'Other · 本地模拟'}]}, ensure_ascii=False).encode()
            self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))))
        if self.headers.get('Authorization') != 'Bearer local-test-only':
            result = json.dumps({'error': {'message': 'Expected test credential'}}).encode()
            self.send_response(401)
            self.send_header('Content-Length', str(len(result)))
            self.end_headers()
            self.wfile.write(result)
            return
        result = {'id': 'local-fixture', 'object': 'chat.completion', 'model': body['model'],
                  'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': '本地模拟请求已完成。'}, 'finish_reason': 'stop'}],
                  'usage': {'prompt_tokens': 8, 'completion_tokens': 8, 'total_tokens': 16}}
        if body.get('stream'):
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Connection', 'close')
            self.end_headers()
            for text in ['本地', '模拟', '请求已完成。']:
                chunk = {'choices': [{'delta': {'content': text}}]}
                self.wfile.write(('data: ' + json.dumps(chunk, ensure_ascii=False) + '\n\n').encode())
                self.wfile.flush()
                time.sleep(.08)
            self.wfile.write(b'data: [DONE]\n\n')
            self.wfile.flush()
            self.close_connection = True
        else:
            data = json.dumps(result, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=17400)
    args = parser.parse_args()
    print('Local fixture on 127.0.0.1:' + str(args.port), flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
