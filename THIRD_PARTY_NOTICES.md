# Third-Party Notices

`pi-agent-rust` incorporates or bundles data, templates, and third-party libraries from the following projects. Their copyright notices and license terms apply to their respective files.

## Bundled Components

1. **pi (`badlogic/pi-mono`)**
   - Usage: Design, behavior compatibility reference, and HTML session export template (`crates/pi-coding-agent/assets/export-html/template.*`)
   - Upstream: https://github.com/badlogic/pi-mono
   - Copyright: Copyright (c) 2026 Earendil Inc.
   - License: MIT

2. **`@earendil-works/pi-ai` Model Catalog Data**
   - Usage: Built-in model catalog data (`crates/pi-ai/data/`, based on `@earendil-works/pi-ai@1.10.0` with subsequent upstream syncs and local updates)
   - Copyright: Copyright (c) 2026 Earendil Inc.
   - License: MIT

3. **highlight.js (`v11.9.0`)**
   - Usage: Bundled syntax highlighter for HTML session export (`crates/pi-coding-agent/assets/export-html/vendor/highlight.min.js`)
   - Upstream: https://github.com/highlightjs/highlight.js
   - Copyright: Copyright (c) 2006, Ivan Sagalaev and contributors
   - License: BSD-3-Clause

4. **marked (`v18.0.11`)**
   - Usage: Bundled Markdown parser for HTML session export (`crates/pi-coding-agent/assets/export-html/vendor/marked.min.js`)
   - Upstream: https://github.com/markedjs/marked
   - Copyright: Copyright (c) 2018-2026, MarkedJS
   - License: MIT

5. **marked-cjk-friendly (`v0.1.2`)**
   - Usage: Bundled CJK emphasis extension for marked (`crates/pi-coding-agent/assets/export-html/vendor/marked-cjk-friendly.min.js`)
   - Upstream: https://github.com/tats-u/marked-cjk-friendly
   - Copyright: Copyright (c) 2024 Tatsunori Uchino, and authors and contributors of original packages
   - License: MIT

---

## License Texts

### MIT License (SPDX: `MIT`)

For components licensed under the MIT License listed above, the terms are identical to the MIT License text included in the repository root [`LICENSE`](LICENSE) file, with each component's respective copyright notice above applying in place of the project's copyright line.

### BSD 3-Clause License (SPDX: `BSD-3-Clause`) — highlight.js

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
