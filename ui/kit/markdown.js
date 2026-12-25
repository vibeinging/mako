'use strict';
// Reusable sanitize-first streaming Markdown & GFM renderer for desktop tools.
// Escapes all raw input before applying inline/block transforms and isolates
// inline code spans before bold/italic/link passes so syntax is never corrupted.
(root => {
  function escapeHtml(v) {
    return typeof root.h === 'function'
      ? root.h(v)
      : String(v ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  function defaultCopyIcon() {
    return typeof root.icon === 'function' ? root.icon('copy') : '';
  }

  function inlineMd(raw) {
    const escaped = escapeHtml(String(raw || '').replace(/\u0000/g, ''));
    const codes = [];
    let s = escaped.replace(/`([^`\n]+)`/g, (_, code) => {
      const idx = codes.push(code) - 1;
      return `\u0000C${idx}\u0000`;
    });
    s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s<]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    s = s.replace(/\*\*\*([^*\n]+?)\*\*\*/g, '<strong><em>$1</em></strong>');
    s = s.replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/~~([^~\n]+?)~~/g, '<del>$1</del>');
    s = s.replace(/(^|[\s(（【「『,，.。;；:：!！?？])\*([^*\s][^*\n]*?[^*\s]|[^*\s])\*(?=$|[\s)）】」』,，.。;；:：!！?？])/g, '$1<em>$2</em>');
    return s.replace(/\u0000C(\d+)\u0000/g, (_, i) => `<code>${codes[Number(i)]}</code>`);
  }

  function splitTableCells(line) {
    const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
    return trimmed.split('|').map(c => c.trim());
  }

  function isTableDelimiter(line) {
    return /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line) ||
      /^\s*\|\s*:?-{3,}:?\s*\|\s*$/.test(line);
  }

  function parseTableAlign(line) {
    return splitTableCells(line).map(cell => {
      const left = cell.startsWith(':');
      const right = cell.endsWith(':');
      if (left && right) return 'center';
      if (right) return 'right';
      return 'left';
    });
  }

  function renderMarkdown(src, opts) {
    const copyIconHtml = opts && typeof opts.copyIconHtml === 'string' ? opts.copyIconHtml : defaultCopyIcon();
    const lines = String(src || '').replace(/\r\n?/g, '\n').split('\n');
    let html = '';
    let i = 0;

    while (i < lines.length) {
      const line = lines[i];
      const trimmed = line.trim();

      if (trimmed === '') {
        i++;
        continue;
      }

      // Fenced code blocks (``` or ~~~)
      const fenceMatch = line.match(/^\s{0,3}(`{3,}|~{3,})(.*)$/);
      if (fenceMatch) {
        const fenceChar = fenceMatch[1][0];
        const fenceLen = fenceMatch[1].length;
        const lang = fenceMatch[2].trim().split(/\s+/)[0] || '';
        const closeRe = new RegExp(`^\\s{0,3}${fenceChar}{${fenceLen},}\\s*$`);
        i++;
        const codeLines = [];
        while (i < lines.length && !closeRe.test(lines[i])) {
          codeLines.push(escapeHtml(lines[i]));
          i++;
        }
        if (i < lines.length) i++;
        html += `<div class="chat-code"><div class="code-top"><span class="code-lang">${escapeHtml(lang || 'text')}</span><button type="button" class="chat-code-copy" data-chat-action="copy-code">${copyIconHtml}<span>复制</span></button></div><pre><code>${codeLines.join('\n')}</code></pre></div>`;
        continue;
      }

      // Horizontal rule
      if (/^\s{0,3}(?:---+|\*\*\*+|___+)\s*$/.test(line)) {
        html += '<hr class="md-hr">';
        i++;
        continue;
      }

      // Headings
      const headingMatch = line.match(/^\s{0,3}(#{1,6})\s+(.*)$/);
      if (headingMatch) {
        const level = headingMatch[1].length;
        const tag = level === 1 ? 'h3' : level === 2 ? 'h4' : level === 3 ? 'h5' : 'h6';
        html += `<${tag} class="md-h md-h${Math.min(level, 4)}">${inlineMd(headingMatch[2].trim())}</${tag}>`;
        i++;
        continue;
      }

      // GFM Table
      if (line.includes('|') && i + 1 < lines.length && isTableDelimiter(lines[i + 1])) {
        const headers = splitTableCells(line);
        const aligns = parseTableAlign(lines[i + 1]);
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim() !== '' && lines[i].includes('|')) {
          rows.push(splitTableCells(lines[i]));
          i++;
        }
        const thead = `<thead><tr>${headers.map((cell, idx) => `<th style="text-align:${aligns[idx] || 'left'}">${inlineMd(cell)}</th>`).join('')}</tr></thead>`;
        const tbody = rows.length
          ? `<tbody>${rows.map(r => `<tr>${headers.map((_, idx) => `<td style="text-align:${aligns[idx] || 'left'}">${inlineMd(r[idx] ?? '')}</td>`).join('')}</tr>`).join('')}</tbody>`
          : '';
        html += `<div class="chat-table-wrap"><table class="chat-table">${thead}${tbody}</table></div>`;
        continue;
      }

      // Blockquote
      if (/^\s{0,3}>\s?/.test(line)) {
        const quoteLines = [];
        while (i < lines.length && /^\s{0,3}>\s?/.test(lines[i])) {
          quoteLines.push(lines[i].replace(/^\s{0,3}>\s?/, ''));
          i++;
        }
        html += `<blockquote class="md-quote">${quoteLines.map(l => l.trim() === '' ? '' : `<p>${inlineMd(l)}</p>`).join('')}</blockquote>`;
        continue;
      }

      // Unordered list
      if (/^\s*[-*+]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*[-*+]\s+/, ''));
          i++;
        }
        html += `<ul>${items.map(item => `<li>${inlineMd(item)}</li>`).join('')}</ul>`;
        continue;
      }

      // Ordered list
      if (/^\s*\d+[.)]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*\d+[.)]\s+/.test(lines[i])) {
          items.push(lines[i].replace(/^\s*\d+[.)]\s+/, ''));
          i++;
        }
        html += `<ol>${items.map(item => `<li>${inlineMd(item)}</li>`).join('')}</ol>`;
        continue;
      }

      // Paragraph: group consecutive plain lines until next block boundary
      const para = [];
      while (i < lines.length) {
        const l = lines[i];
        if (
          l.trim() === '' ||
          /^\s{0,3}(`{3,}|~{3,})/.test(l) ||
          /^\s{0,3}(#{1,6})\s+/.test(l) ||
          /^\s{0,3}(?:---+|\*\*\*+|___+)\s*$/.test(l) ||
          /^\s{0,3}>\s?/.test(l) ||
          /^\s*[-*+]\s+/.test(l) ||
          /^\s*\d+[.)]\s+/.test(l) ||
          (l.includes('|') && i + 1 < lines.length && isTableDelimiter(lines[i + 1]))
        ) {
          break;
        }
        para.push(inlineMd(l));
        i++;
      }
      if (para.length) html += `<p>${para.join('<br>')}</p>`;
    }

    return html;
  }

  const api = { escapeHtml, inlineMd, renderMarkdown };
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  } else {
    root.DesktopMarkdown = api;
  }
})(globalThis);
