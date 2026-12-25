const { test } = require('node:test');
const assert = require('node:assert/strict');
const { renderMarkdown, inlineMd } = require('../ui/app/chat.js');
const kitMd = require('../ui/kit/markdown.js');

test('escapes HTML before formatting so raw markup cannot inject', () => {
  const html = renderMarkdown('<script>alert(1)</script> **safe** [bad](javascript:alert(1)) [ok](https://example.com/a?x=1&y=2)');
  assert.ok(!html.includes('<script>'));
  assert.ok(html.includes('&lt;script&gt;alert(1)&lt;/script&gt;'));
  assert.ok(html.includes('<strong>safe</strong>'));
  assert.ok(!html.includes('href="javascript:'));
  assert.ok(html.includes('<a href="https://example.com/a?x=1&amp;y=2" target="_blank" rel="noopener noreferrer">ok</a>'));
});

test('protects inline code from bold/italic/link transforms', () => {
  const html = inlineMd('Use `a ** b * c` and **bold** and *italic* and ~~old~~');
  assert.ok(html.includes('<code>a ** b * c</code>'));
  assert.ok(html.includes('<strong>bold</strong>'));
  assert.ok(html.includes('<em>italic</em>'));
  assert.ok(html.includes('<del>old</del>'));
});

test('renders headings, ordered/unordered lists, blockquotes, hr, code blocks and GFM tables', () => {
  const md = [
    '# Title',
    '## Sub',
    '> Quote line',
    '',
    '- bullet one',
    '- bullet two',
    '',
    '1. step one',
    '2. step two',
    '',
    '| Key | Value |',
    '| :--- | ---: |',
    '| `timeout` | 30s |',
    '',
    '---',
    '',
    '```go',
    'fmt.Println("hi <world>")',
    '```',
  ].join('\n');
  const html = renderMarkdown(md);
  assert.ok(html.includes('<h3 class="md-h md-h1">Title</h3>'));
  assert.ok(html.includes('<h4 class="md-h md-h2">Sub</h4>'));
  assert.ok(html.includes('<blockquote class="md-quote"><p>Quote line</p></blockquote>'));
  assert.ok(html.includes('<ul><li>bullet one</li><li>bullet two</li></ul>'));
  assert.ok(html.includes('<ol><li>step one</li><li>step two</li></ol>'));
  assert.ok(html.includes('<table class="chat-table">'));
  assert.ok(html.includes('<td style="text-align:left"><code>timeout</code></td>'));
  assert.ok(html.includes('<td style="text-align:right">30s</td>'));
  assert.ok(html.includes('<hr class="md-hr">'));
  assert.ok(html.includes('<span class="code-lang">go</span>'));
  assert.ok(html.includes('fmt.Println(&quot;hi &lt;world&gt;&quot;)'));
});

test('handles unclosed streaming code fences gracefully', () => {
  const html = renderMarkdown('Before\n```js\nconst x = 1;');
  assert.ok(html.includes('<p>Before</p>'));
  assert.ok(html.includes('<span class="code-lang">js</span>'));
  assert.ok(html.includes('const x = 1;'));
});

test('standalone ui/kit/markdown.js renders identically without any Mako app globals', () => {
  const out = kitMd.renderMarkdown('# Kit\n\nUse `code` and **bold**', { copyIconHtml: '<svg></svg>' });
  assert.ok(out.includes('<h3 class="md-h md-h1">Kit</h3>'));
  assert.ok(out.includes('<code>code</code>'));
  assert.ok(out.includes('<strong>bold</strong>'));
});
