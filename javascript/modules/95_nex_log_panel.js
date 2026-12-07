(function () {
    'use strict';

    // ------------------------------------------------------------------
    // Pure helpers (also exercised headlessly by the verification script)
    // ------------------------------------------------------------------

    const MAX_COMPARE = 4;
    const SAME_SCALE_MIN_CARD = 96;
    const SAME_SCALE_MAX_CARD = 720;
    const UNKNOWN_CARD_WIDTH = 220;

    function escapeHtml(value) {
        return String(value == null ? '' : value)
            .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    }

    function posInt(value) {
        const n = Number(value);
        return Number.isFinite(n) && n > 0 ? Math.round(n) : 0;
    }

    function dimsText(entry) {
        const w = posInt(entry && entry.width);
        const h = posInt(entry && entry.height);
        return w && h ? w + '×' + h : '';
    }

    function numericOrNull(value) {
        const n = parseFloat(value);
        return Number.isFinite(n) ? n : null;
    }

    // ---- keywords: multi-key sort, isolation, pills ----------------------

    /** Lowercase prompt text with weights/brackets unwrapped and `_` read as a space: `((high_angle:1.2))` -> `high angle`. */
    function normalizePromptForKeywords(text) {
        let out = String(text == null ? '' : text).toLowerCase().replace(/\\\(/g, '\u0001').replace(/\\\)/g, '\u0002');
        const weighted = /\(([^()]*?)(?::\s*-?\d+(?:\.\d+)?)?\)/g;
        const square = /\[([^\[\]]*)\]/g;
        for (let guard = 0; guard < 50; guard += 1) {
            const next = out.replace(weighted, '$1').replace(square, '$1');
            if (next === out) break;
            out = next;
        }
        return out.replace(/\u0001/g, '(').replace(/\u0002/g, ')').replace(/_/g, ' ').replace(/\s+/g, ' ').trim();
    }

    /** Sort keys from the Keywords box: one key per line (or `;`-separated on one line); `Label:` optional; buckets split on `,`, alternatives on `|`. */
    function parseKeywordSpec(specText) {
        let lines = String(specText == null ? '' : specText).split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
        if (lines.length === 1 && lines[0].includes(';')) lines = lines[0].split(';').map((l) => l.trim()).filter(Boolean);
        const keys = [];
        lines.forEach((line) => {
            let label = '';
            let body = line;
            const colon = line.indexOf(':');
            const firstSep = line.search(/[,|]/);
            if (colon >= 0 && (firstSep < 0 || colon < firstSep)) {
                label = line.slice(0, colon).trim();
                body = line.slice(colon + 1);
            }
            const buckets = [];
            body.split(',').forEach((chunk) => {
                const raw = chunk.split('|').map((a) => a.trim()).filter(Boolean);
                const terms = [];
                raw.forEach((alt) => { const term = normalizePromptForKeywords(alt); if (term && !terms.includes(term)) terms.push(term); });
                if (terms.length) buckets.push({ label: raw[0], terms });
            });
            if (buckets.length) keys.push({ label: label || 'Key ' + (keys.length + 1), buckets });
        });
        keys.forEach((key, index) => { if (!key.label) key.label = 'Key ' + (index + 1); });
        return keys;
    }

    const TERM_RE_CACHE = new Map();
    function termRegex(term) {
        let re = TERM_RE_CACHE.get(term);
        if (!re) {
            re = new RegExp('(?:^|[^a-z0-9])' + term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&') + '(?=$|[^a-z0-9])');
            if (TERM_RE_CACHE.size > 2000) TERM_RE_CACHE.clear();
            TERM_RE_CACHE.set(term, re);
        }
        return re;
    }

    /** Per key: the first bucket (in the user's order) whose term appears as whole words in the entry's prompt. */
    function matchEntryKeywords(entry, keys) {
        const text = normalizePromptForKeywords(entry && entry.prompt);
        const indices = [];
        const labels = [];
        (keys || []).forEach((key) => {
            let at = -1;
            for (let b = 0; b < key.buckets.length && at < 0; b += 1) {
                if (key.buckets[b].terms.some((term) => termRegex(term).test(text))) at = b;
            }
            indices.push(at);
            labels.push(at >= 0 ? key.buckets[at].label : '');
        });
        const matchedCount = indices.filter((i) => i >= 0).length;
        return { indices, labels, matchedCount, anyMatched: matchedCount > 0, allMatched: indices.length > 0 && matchedCount === indices.length };
    }

    /** `Only matched` and the clicked pill, both display-only. `activePill`: {keyIndex, bucketIndex}; keyIndex -1 + bucketIndex -1 = unmatched. */
    function filterEntriesByKeywords(entries, keys, options) {
        if (!keys || !keys.length) return entries.slice();
        const opts = options || {};
        const match = opts.matcher || ((entry) => matchEntryKeywords(entry, keys));
        return entries.filter((entry) => {
            const m = match(entry);
            if (opts.onlyMatched && !(opts.matchMode === 'any' ? m.anyMatched : m.allMatched)) return false;
            const pill = opts.activePill;
            if (pill) {
                if (pill.keyIndex < 0) return !m.anyMatched;
                return m.indices[pill.keyIndex] === pill.bucketIndex;
            }
            return true;
        });
    }

    /** Pill counts for the bar: All, one pill per bucket (per key), and Unmatched. */
    function keywordPillModel(entries, keys, matcher) {
        const match = matcher || ((entry) => matchEntryKeywords(entry, keys));
        const pills = [];
        keys.forEach((key, keyIndex) => key.buckets.forEach((bucket, bucketIndex) => {
            pills.push({ keyIndex, bucketIndex, label: (keys.length > 1 ? key.label + ': ' : '') + bucket.label, count: 0 });
        }));
        let unmatched = 0;
        entries.forEach((entry) => {
            const m = match(entry);
            if (!m.anyMatched) unmatched += 1;
            m.indices.forEach((bucketIndex, keyIndex) => {
                if (bucketIndex >= 0) pills.find((pill) => pill.keyIndex === keyIndex && pill.bucketIndex === bucketIndex).count += 1;
            });
        });
        return { total: entries.length, pills, unmatched };
    }

    function entryLogFolderSpec(log) {
        if (!log) return '';
        if (log.rel_dir) return log.rel_dir;
        return log.root_id && log.root_id !== 'main' ? log.root_id + '::' : '';
    }

    /** Stable sort of entries. `sort`: log | model | time | seed | area | keywords. `reverse` flips the result. */
    function sortEntries(entries, sort, reverse, keys) {
        if (sort === 'keywords' && keys && keys.length) {
            const rows = entries.map((entry, index) => ({ entry, index, m: matchEntryKeywords(entry, keys) }));
            const rank = (i) => (i < 0 ? Infinity : i);
            rows.sort((a, b) => {
                for (let k = 0; k < keys.length; k += 1) {
                    const x = rank(a.m.indices[k]);
                    const y = rank(b.m.indices[k]);
                    if (x !== y) return x < y ? -1 : 1;
                }
                return a.index - b.index;
            });
            const sorted = rows.map((row) => row.entry);
            return reverse ? sorted.reverse() : sorted;
        }
        const rows = entries.map((entry, index) => ({ entry, index }));
        const nullsLast = (a, b) => (a === null ? (b === null ? 0 : 1) : (b === null ? -1 : (a < b ? -1 : (a > b ? 1 : 0))));
        const keyOf = {
            log: () => 0,
            model: (e) => String(e.model || '').toLowerCase() || null,
            time: (e) => e.timestamp || null,
            seed: (e) => numericOrNull(e.seed),
            area: (e) => (posInt(e.width) && posInt(e.height) ? posInt(e.width) * posInt(e.height) : null),
        }[sort] || (() => 0);
        rows.sort((a, b) => nullsLast(keyOf(a.entry), keyOf(b.entry)) || (a.index - b.index));
        const sorted = rows.map((row) => row.entry);
        return reverse ? sorted.reverse() : sorted;
    }

    function filterByResolution(entries, resolutionKey) {
        if (!resolutionKey || resolutionKey === 'all') return entries.slice();
        return entries.filter((entry) => entry.resolution_key === resolutionKey);
    }

    /** Group entries. `mode`: none | size | model | source | keyword (by the first key's bucket). Returns [{key, label, entries}]. */
    function groupEntries(entries, mode, keys) {
        if (mode === 'keyword' && keys && keys.length) {
            const buckets = keys[0].buckets.map((bucket) => ({ key: bucket.label, label: bucket.label, entries: [] }));
            const rest = { key: '', label: '(unmatched)', entries: [] };
            entries.forEach((entry) => {
                const at = matchEntryKeywords(entry, [keys[0]]).indices[0];
                (at >= 0 ? buckets[at] : rest).entries.push(entry);
            });
            return buckets.filter((g) => g.entries.length).concat(rest.entries.length ? [rest] : []);
        }
        if (mode !== 'size' && mode !== 'model' && mode !== 'source') {
            return [{ key: '', label: '', entries }];
        }
        const order = [];
        const buckets = new Map();
        entries.forEach((entry) => {
            let key;
            let label;
            if (mode === 'size') { key = entry.resolution_key || 'unknown'; label = key === 'unknown' ? 'Unknown size' : key.replace('x', '×'); }
            else if (mode === 'model') { key = entry.model || ''; label = key || '(no model)'; }
            else { key = entry.source_log || ''; label = entry.source_display || key; }
            if (!buckets.has(key)) { buckets.set(key, { key, label, entries: [] }); order.push(key); }
            buckets.get(key).entries.push(entry);
        });
        const groups = order.map((key) => buckets.get(key));
        if (mode === 'size') {
            const area = (g) => { const e = g.entries[0]; return posInt(e.width) * posInt(e.height); };
            groups.sort((a, b) => area(b) - area(a));
        } else if (mode === 'model') {
            groups.sort((a, b) => a.label.toLowerCase().localeCompare(b.label.toLowerCase()));
        }
        return groups;
    }

    /** Uniform scale used by Same Scale: the requested scale, lowered only so the largest image stays usable. */
    function effectiveSameScale(entries, scale, maxCardWidth) {
        const cap = maxCardWidth || SAME_SCALE_MAX_CARD;
        const widest = entries.reduce((max, entry) => Math.max(max, posInt(entry.width)), 0);
        return widest > 0 ? Math.min(scale, cap / widest) : scale;
    }

    /** Card image width in Same Scale: true pixel width times scale, clamped to a usable range. */
    function sameScaleWidth(entry, scale, maxCardWidth) {
        const w = posInt(entry && entry.width);
        if (!w) return UNKNOWN_CARD_WIDTH;
        const cap = maxCardWidth || SAME_SCALE_MAX_CARD;
        return Math.min(cap, Math.max(SAME_SCALE_MIN_CARD, Math.round(w * scale)));
    }

    function previewSrc(entry, cacheBuster) {
        if (!entry || !entry.preview_url) return '';
        return entry.preview_url + (cacheBuster ? '&v=' + encodeURIComponent(cacheBuster) : '');
    }

    function lockLabel(lock) {
        if (!lock || !lock.locked) return '';
        return { running: 'RUNNING', queued: 'QUEUED', designated: 'ACTIVE OUTPUT' }[lock.reason] || 'LOCKED';
    }

    function compareItemFor(entry, cacheBuster) {
        return {
            url: previewSrc(entry, cacheBuster),
            fullUrl: entry.full_url,
            isPreview: !!entry.has_preview,
            filename: entry.filename,
            model: entry.model,
            width: entry.width,
            height: entry.height,
            sourceLog: entry.source_log,
        };
    }

    function rawLogUrl(relLog) {
        const text = String(relLog || '');
        const at = text.indexOf('::');
        const encode = (rel) => rel.split('/').map(encodeURIComponent).join('/');
        if (at > 0) return '/api/logs/raw-root/' + encodeURIComponent(text.slice(0, at)) + '/' + encode(text.slice(at + 2));
        return '/api/logs/raw/' + encode(text);
    }

    /** Logs grouped under their workspace folder, in the folders' order: [{root, logs}]. */
    function groupLogsByRoot(logs, roots) {
        return (roots || []).map((root) => ({ root, logs: (logs || []).filter((log) => (log.root_id || 'main') === root.id) }));
    }

    /** Size buckets of the given entries, shaped and ordered like the server's `resolutions`. */
    function computeResolutions(entries) {
        const buckets = new Map();
        entries.forEach((entry) => {
            const key = entry.resolution_key || 'unknown';
            if (!buckets.has(key)) buckets.set(key, { key, width: key === 'unknown' ? null : entry.width, height: key === 'unknown' ? null : entry.height, count: 0 });
            buckets.get(key).count += 1;
        });
        return Array.from(buckets.values()).sort((a, b) => ((a.key === 'unknown') - (b.key === 'unknown')) || (b.count - a.count) || (a.key < b.key ? -1 : (a.key > b.key ? 1 : 0)));
    }

    function backfillTargetFor(log) {
        return (log && (log.rel_dir || log.rel_log)) || '';
    }

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = {
            escapeHtml, dimsText, sortEntries, filterByResolution, groupEntries, effectiveSameScale,
            sameScaleWidth, previewSrc, lockLabel, compareItemFor, backfillTargetFor, rawLogUrl, groupLogsByRoot, computeResolutions,
            normalizePromptForKeywords, parseKeywordSpec, matchEntryKeywords, filterEntriesByKeywords, keywordPillModel, entryLogFolderSpec,
        };
    }
    if (typeof window === 'undefined' || typeof document === 'undefined') return;

    // ------------------------------------------------------------------
    // Panel
    // ------------------------------------------------------------------

    const HIDDEN_KEY = 'nex-log-panel-hidden-folders';
    function loadHidden() {
        try {
            const raw = window.localStorage && window.localStorage.getItem(HIDDEN_KEY);
            const list = raw ? JSON.parse(raw) : [];
            return new Set(Array.isArray(list) ? list.filter((v) => typeof v === 'string') : []);
        } catch (error) { return new Set(); }
    }
    function saveHidden(set) {
        try { if (window.localStorage) window.localStorage.setItem(HIDDEN_KEY, JSON.stringify(Array.from(set))); } catch (error) { /* display preference only */ }
    }

    const API = '/api/logs';
    const POLL_MS = 500;
    const LIST_MAX_AGE_MS = 30000;  // a list older than this is rescanned when the tab is shown again, never on a timer

    async function api(path, options) {
        const response = await fetch(API + path, options);
        let payload = null;
        try { payload = await response.json(); } catch (error) { payload = null; }
        if (!response.ok) {
            const error = new Error((payload && payload.detail) ? String(payload.detail) : 'HTTP ' + response.status);
            error.status = response.status;
            throw error;
        }
        return payload;
    }

    function postJson(path, body) {
        return api(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
    }

    class NexLogPanel extends HTMLElement {
        constructor() {
            super();
            this.state = {
                logs: [], roots: [], collapsedRoots: new Set(), filter: '', checked: new Set(), listError: '', listLoadedAt: 0,
                hideMissing: false, cleanPlan: null,
                addFolder: { open: false, path: '', label: '', error: '', busy: false, picking: false, browse: null },
                backfill: { state: 'idle' }, cacheBuster: '', listLoading: false, fullscreen: false, sidebarHidden: false,
                entries: [], resolutions: [], loadedLogs: [], loading: false, galleryError: '',
                sort: 'log', reverse: false, group: 'none', resolution: 'all',
                layout: 'uniform', size: 220, scale: 30,
                captions: { model: true, prompt: false, filename: false, source: false },
                compare: [], notice: '',
                kw: { open: false, text: '', keys: [], onlyMatched: false, matchMode: 'all', pill: null },
                unloggedFolders: [], syncPlan: null, fixPlan: null,
                hidden: loadHidden(), showHidden: false,
            };
            this._kwCache = null;
            this.pollTimer = null;
            this.noticeTimer = null;
            this._portaling = false;  // true while the element is moved between its tab slot and the full-screen host
            this._anchor = null;
            this._fsHost = null;
            this.onCompareClosed = () => { this.state.compare = []; this.renderGallery(); };
            this.onKeydown = (event) => this.handleKeydown(event);
        }

        connectedCallback() {
            if (this._portaling) return;
            if (this.dataset.ready) return;
            this.dataset.ready = '1';
            this.buildSkeleton();
            this.addEventListener('click', (event) => this.handleClick(event));
            this.addEventListener('change', (event) => this.handleChange(event));
            this.addEventListener('input', (event) => this.handleInput(event));
            window.addEventListener('nex-compare:closed', this.onCompareClosed);
            document.addEventListener('keydown', this.onKeydown);
            // The list is scanned when the tab is shown and the list is missing or older than LIST_MAX_AGE_MS, so an
            // Output Folder change shows up on the next visit. Never on a timer: a rescan walks the whole outputs tree,
            // which a cloud drive cannot afford. Refresh and a finished backfill also rescan.
            if (typeof IntersectionObserver === 'function') {
                this.observer = new IntersectionObserver((records) => {
                    if (records.some((r) => r.isIntersecting)) this.ensureListLoaded();
                });
                this.observer.observe(this);
            } else {
                this.ensureListLoaded();
            }
        }

        disconnectedCallback() {
            if (this._portaling) return;
            document.body.classList.remove('nlp-fullscreen-open');
            document.removeEventListener('keydown', this.onKeydown);
            window.removeEventListener('nex-compare:closed', this.onCompareClosed);
            window.clearInterval(this.pollTimer);
            window.clearTimeout(this.noticeTimer);
            if (this.observer) this.observer.disconnect();
        }

        $(selector) { return this.querySelector(selector); }

        // ---- skeleton -------------------------------------------------

        buildSkeleton() {
            this.innerHTML = `
                <div class="nlp-shell">
                    <aside class="nlp-side">
                        <div class="nlp-side-head">
                            <input type="text" data-role="filter" placeholder="Filter logs or folders..." autocomplete="off">
                            <button type="button" class="nlp-btn" data-act="refresh" title="Rescan the workspace folders">Refresh</button>
                            <button type="button" class="nlp-btn" data-act="add-folder" title="Add another folder of logs to this workspace">+ Add Folder</button>
                        </div>
                        <div class="nlp-addfolder" data-role="add-folder" hidden></div>
                        <div class="nlp-side-tools">
                            <button type="button" class="nlp-btn" data-act="select-all">All</button>
                            <button type="button" class="nlp-btn" data-act="select-none">None</button>
                            <button type="button" class="nlp-btn" data-act="select-missing" title="Check logs whose images lack a preview">Missing Previews</button>
                            <button type="button" class="nlp-btn" data-act="hide-shown" title="Hide every folder in the list that matches the filter (display only; nothing on disk changes)">Hide Shown</button>
                            <button type="button" class="nlp-btn" data-act="toggle-hidden" data-role="hidden-btn" title="Show or hide the folders you hid">Hidden (0)</button>
                            <span class="nlp-muted" data-role="checked-count"></span>
                        </div>
                        <button type="button" class="nlp-btn nlp-primary nlp-wide" data-act="backfill-selected" title="Create 1024px previews for checked logs and their folders">Create Previews (Selected)</button>
                        <button type="button" class="nlp-btn nlp-wide" data-act="clean-selected" title="Remove log entries whose image file is gone, from the checked logs (a backup is kept)">Clean Missing (Selected)</button>
                        <div class="nlp-clean" data-role="clean" hidden></div>
                        <div class="nlp-sync" data-role="sync" hidden></div>
                        <div class="nlp-fix" data-role="fix" hidden></div>
                        <div class="nlp-backfill" data-role="backfill" hidden></div>
                        <p class="nlp-error" data-role="list-error" hidden></p>
                        <div class="nlp-list" data-role="list"></div>
                    </aside>
                    <section class="nlp-main">
                        <div class="nlp-toolbar">
                            <button type="button" class="nlp-btn nlp-primary" data-act="load-checked">Load Checked Logs</button>
                            <label>Sort <select data-role="sort">
                                <option value="log">Log order</option><option value="model">Model (A–Z)</option>
                                <option value="time">Time</option><option value="seed">Seed</option><option value="area">Resolution (area)</option>
                                <option value="keywords">Keywords</option>
                            </select></label>
                            <label class="nlp-check"><input type="checkbox" data-role="reverse"> Reverse</label>
                            <label>Group <select data-role="group">
                                <option value="none">None</option><option value="size">By Size (W×H)</option>
                                <option value="model">By Model</option><option value="source">By Source Log</option><option value="keyword">By Keyword</option>
                            </select></label>
                            <label>Size <select data-role="resolution"><option value="all">All sizes</option></select></label>
                            <label class="nlp-check" title="Hide entries whose image file is gone (display only; the log is not changed)"><input type="checkbox" data-role="hide-missing"> Hide missing</label>
                            <button type="button" class="nlp-btn" data-act="toggle-kw" data-role="kw-btn" title="Sort and isolate by keywords in the prompt">Keywords</button>
                            <span class="nlp-spacer"></span>
                            <button type="button" class="nlp-btn" data-act="toggle-sidebar" title="Hide or show the log list">Hide Logs</button>
                            <button type="button" class="nlp-btn" data-act="toggle-fullscreen" title="Fill the browser window (Esc to exit)">Full Screen</button>
                        </div>
                        <div class="nlp-kw-panel" data-role="kw-panel" hidden>
                            <textarea data-role="kw-spec" rows="2" spellcheck="false" placeholder="One sort key per line, e.g. classroom | school, street, station"></textarea>
                            <div class="nlp-kw-controls">
                                <button type="button" class="nlp-btn nlp-primary" data-act="kw-apply" title="Apply (Enter in the box; Shift+Enter for a new line)">Apply</button>
                                <button type="button" class="nlp-btn" data-act="kw-clear">Clear</button>
                                <label class="nlp-check" title="Hide entries that do not match (display only; the log is not changed)"><input type="checkbox" data-role="kw-only-matched"> Only matched</label>
                                <select data-role="kw-match-mode" hidden><option value="all">Match all keys</option><option value="any">Match any key</option></select>
                            </div>
                            <div class="nlp-kw-pills" data-role="kw-pills"></div>
                        </div>
                        <div class="nlp-toolbar">
                            <label>Layout <select data-role="layout">
                                <option value="uniform">Uniform</option><option value="natural">Natural</option><option value="same-scale">Same Scale</option>
                            </select></label>
                            <label><span data-role="size-label">Card</span> <input type="range" data-role="size"></label>
                            <span class="nlp-captions">
                                <label class="nlp-check"><input type="checkbox" data-caption="model" checked> Model</label>
                                <label class="nlp-check"><input type="checkbox" data-caption="prompt"> Prompt</label>
                                <label class="nlp-check"><input type="checkbox" data-caption="filename"> Filename</label>
                                <label class="nlp-check"><input type="checkbox" data-caption="source"> Source</label>
                            </span>
                            <span class="nlp-spacer"></span>
                            <button type="button" class="nlp-btn nlp-primary" data-act="open-compare" data-role="compare-btn" disabled>Compare (0/4)</button>
                            <button type="button" class="nlp-btn" data-act="clear-compare">Clear Compare</button>
                            <button type="button" class="nlp-btn" data-act="clear-gallery" title="Remove the loaded images from the gallery (logs and files are not changed)">Clear</button>
                            <span class="nlp-badge" data-role="loaded-count"></span>
                        </div>
                        <p class="nlp-notice" data-role="notice"></p>
                        <div class="nlp-gallery-scroll"><div data-role="gallery"></div></div>
                    </section>
                </div>`;
            this.syncSizeControl();
            this.renderList();
            this.renderGallery();
            this.renderAddFolder();
            this.renderClean();
            this.renderSync();
            this.renderFix();
            this.renderKeywordPanel();
        }

        syncSizeControl() {
            const input = this.$('[data-role="size"]');
            const label = this.$('[data-role="size-label"]');
            if (this.state.layout === 'same-scale') {
                input.min = '15'; input.max = '60'; input.step = '1'; input.value = String(this.state.scale);
                label.textContent = 'Scale ' + this.state.scale + '%';
            } else {
                input.min = '140'; input.max = '420'; input.step = '10'; input.value = String(this.state.size);
                label.textContent = 'Card ' + this.state.size + 'px';
            }
        }

        notify(text) {
            this.state.notice = text;
            const node = this.$('[data-role="notice"]');
            node.textContent = text;
            node.classList.toggle('is-visible', Boolean(text));
            window.clearTimeout(this.noticeTimer);
            if (text) this.noticeTimer = window.setTimeout(() => this.notify(''), 3200);
        }

        // ---- events ---------------------------------------------------

        handleInput(event) {
            const target = event.target;
            if (target.matches('[data-role="filter"]')) {
                this.state.filter = target.value;
                this.renderList();
            } else if (target.matches('[data-role="af-path"]')) {
                this.state.addFolder.path = target.value;
            } else if (target.matches('[data-role="af-label"]')) {
                this.state.addFolder.label = target.value;
            } else if (target.matches('[data-role="kw-spec"]')) {
                this.state.kw.text = target.value;
            } else if (target.matches('[data-role="size"]')) {
                const value = Number(target.value);
                if (this.state.layout === 'same-scale') this.state.scale = value; else this.state.size = value;
                this.syncSizeControl();
                this.applyGalleryStyle();
                if (this.state.layout === 'same-scale') this.renderGallery();
            }
        }

        handleChange(event) {
            const target = event.target;
            const role = target.dataset && target.dataset.role;
            if (target.dataset && target.dataset.logCheck !== undefined) {
                if (target.checked) this.state.checked.add(target.dataset.logCheck); else this.state.checked.delete(target.dataset.logCheck);
                this.updateCheckedCount();
                return;
            }
            if (target.dataset && target.dataset.caption) {
                this.state.captions[target.dataset.caption] = target.checked;
                this.renderGallery();
                return;
            }
            if (role === 'clean-orphans') { if (this.state.cleanPlan) this.state.cleanPlan.orphans = target.checked; return; }
            if (role === 'sync-no-meta') { this.rerunSync({ includeNoMeta: target.checked }); return; }
            if (role === 'sync-previews') { if (this.state.syncPlan) this.state.syncPlan.previews = target.checked; return; }
            if (role === 'sync-target') { this.rerunSync({ targetLog: target.value || null }); return; }
            if (role === 'kw-only-matched') { this.state.kw.onlyMatched = target.checked; this.afterKeywordChange(); return; }
            if (role === 'kw-match-mode') { this.state.kw.matchMode = target.value === 'any' ? 'any' : 'all'; this.afterKeywordChange(); return; }
            if (role === 'hide-missing') {
                this.state.hideMissing = target.checked;
                this.renderResolutionOptions();
                const keys = this.resolutionBuckets().map((r) => r.key);
                if (this.state.resolution !== 'all' && !keys.includes(this.state.resolution)) this.state.resolution = 'all';
                this.renderResolutionOptions();
                this.renderGallery();
                return;
            }
            if (role === 'sort') this.state.sort = target.value;
            else if (role === 'reverse') this.state.reverse = target.checked;
            else if (role === 'group') this.state.group = target.value;
            else if (role === 'resolution') this.state.resolution = target.value;
            else if (role === 'layout') { this.state.layout = target.value; this.syncSizeControl(); }
            else return;
            this.renderGallery();
        }

        handleClick(event) {
            const actNode = event.target.closest('[data-act]');
            if (actNode) {
                this.runAction(actNode.dataset.act, actNode, event);
                return;
            }
            const card = event.target.closest('.nlp-card');
            if (card && !event.target.closest('a, button')) this.toggleCompare(card.dataset.key);
        }

        runAction(act, node, event) {
            const logRel = node.dataset.log || '';
            if (act === 'refresh') this.refreshList();
            else if (act === 'select-all') { this.visibleLogs().forEach((l) => this.state.checked.add(l.rel_log)); this.renderList(); }
            else if (act === 'select-none') { this.visibleLogs().forEach((l) => this.state.checked.delete(l.rel_log)); this.renderList(); }
            else if (act === 'select-missing') {
                this.state.checked = new Set(this.state.logs.filter((l) => l.previews_missing > 0).map((l) => l.rel_log));
                this.renderList();
            } else if (act === 'backfill-selected') {
                const targets = this.state.logs.filter((l) => this.state.checked.has(l.rel_log)).map(backfillTargetFor);
                this.startBackfill(Array.from(new Set(targets)));
            } else if (act === 'backfill-log') {
                const log = this.state.logs.find((l) => l.rel_log === logRel);
                if (log) this.startBackfill([backfillTargetFor(log)]);
            } else if (act === 'load-log') this.loadLogs([logRel]);
            else if (act === 'load-checked') this.loadLogs(this.state.logs.filter((l) => this.state.checked.has(l.rel_log)).map((l) => l.rel_log));
            else if (act === 'cancel-backfill') this.cancelBackfill();
            else if (act === 'compare') { event.stopPropagation(); this.toggleCompare(node.closest('.nlp-card').dataset.key); }
            else if (act === 'stage') { event.stopPropagation(); this.stageEntry(node); }
            else if (act === 'open-compare') this.openCompare();
            else if (act === 'clear-compare') { this.state.compare = []; this.renderGallery(); }
            else if (act === 'clear-gallery') {
                Object.assign(this.state, { entries: [], resolutions: [], loadedLogs: [], compare: [], galleryError: '', resolution: 'all' });
                this.renderResolutionOptions();
                this.renderGallery();
            }
            else if (act === 'toggle-sidebar') this.setSidebarHidden(!this.state.sidebarHidden);
            else if (act === 'toggle-fullscreen') this.setFullscreen(!this.state.fullscreen);
            else if (act === 'toggle-root') this.toggleRoot(node.dataset.root);
            else if (act === 'remove-root') this.removeRoot(node.dataset.root);
            else if (act === 'add-folder') this.openAddFolder();
            else if (act === 'af-cancel') { this.state.addFolder = { open: false, path: '', label: '', error: '', busy: false, browse: null }; this.renderAddFolder(); }
            else if (act === 'af-add') this.addFolder();
            else if (act === 'af-browse') this.pickFolder();
            else if (act === 'af-go') this.browseFolders(node.dataset.path || '');
            else if (act === 'af-use') { this.state.addFolder.path = node.dataset.path || ''; this.renderAddFolder(); }
            else if (act === 'clean-log') this.startClean([logRel]);
            else if (act === 'clean-selected') {
                const rels = this.state.logs.filter((l) => this.state.checked.has(l.rel_log) && Number(l.images_missing) > 0).map((l) => l.rel_log);
                if (rels.length) this.startClean(rels); else this.notify('None of the checked logs have missing images.');
            } else if (act === 'clean-confirm') this.confirmClean();
            else if (act === 'clean-cancel' || act === 'clean-close') { this.state.cleanPlan = null; this.renderClean(); }
            else if (act === 'toggle-kw') { this.state.kw.open = !this.state.kw.open; this.renderKeywordPanel(); }
            else if (act === 'kw-apply') this.applyKeywords();
            else if (act === 'kw-clear') this.clearKeywords();
            else if (act === 'kw-pill') this.clickKeywordPill(node.dataset.keyIndex, node.dataset.bucketIndex);
            else if (act === 'hide-folder') {
                const spec = node.dataset.folder || '';
                this.setFoldersHidden([spec], !this.isHidden(spec));
            } else if (act === 'hide-shown') this.hideShown();
            else if (act === 'toggle-hidden') { this.state.showHidden = !this.state.showHidden; this.renderList(); }
            else if (act === 'load-folder') this.loadLogs(this.state.logs.filter((l) => entryLogFolderSpec(l) === (node.dataset.folder || '')).map((l) => l.rel_log));
            else if (act === 'backfill-folder') {
                const first = this.state.logs.find((l) => entryLogFolderSpec(l) === (node.dataset.folder || ''));
                if (first) this.startBackfill([backfillTargetFor(first)]);
            } else if (act === 'clean-folder') {
                const rels = this.state.logs.filter((l) => entryLogFolderSpec(l) === (node.dataset.folder || '') && Number(l.images_missing) > 0).map((l) => l.rel_log);
                if (rels.length) this.startClean(rels); else this.notify('No log in this folder has missing images.');
            } else if (act === 'check-folder') {
                const inFolder = this.state.logs.filter((l) => entryLogFolderSpec(l) === (node.dataset.folder || ''));
                const all = inFolder.every((l) => this.state.checked.has(l.rel_log));
                inFolder.forEach((l) => { if (all) this.state.checked.delete(l.rel_log); else this.state.checked.add(l.rel_log); });
                this.renderList();
            } else if (act === 'sync-open') this.startSync(node.dataset.folder || '');
            else if (act === 'sync-confirm') this.confirmSync();
            else if (act === 'sync-cancel' || act === 'sync-close') { this.state.syncPlan = null; this.renderSync(); }
            else if (act === 'fix-open') this.startFix([logRel]);
            else if (act === 'fix-confirm') this.confirmFix();
            else if (act === 'fix-cancel' || act === 'fix-close') { this.state.fixPlan = null; this.renderFix(); }
        }

        // ---- layout: collapsible log list and full-screen portal -----------

        setSidebarHidden(hidden) {
            this.state.sidebarHidden = !!hidden;
            const shell = this.$('.nlp-shell');
            if (shell) shell.classList.toggle('is-sidebar-hidden', this.state.sidebarHidden);
            const button = this.$('[data-act="toggle-sidebar"]');
            if (button) button.textContent = this.state.sidebarHidden ? 'Show Logs' : 'Hide Logs';
        }

        setFullscreen(on) {
            on = !!on;
            if (on === this.state.fullscreen) return;
            this._portaling = true;  // moving the element fires disconnected/connected callbacks; neither may reset state
            try {
                if (on) {
                    const host = document.getElementById('nex-log-fullscreen-host') || document.createElement('div');
                    host.id = 'nex-log-fullscreen-host';
                    host.className = 'nlp-fullscreen-host';
                    const anchor = document.createElement('div');
                    anchor.className = 'nlp-anchor';
                    anchor.hidden = true;
                    if (this.parentNode) this.parentNode.insertBefore(anchor, this);
                    document.body.appendChild(host);
                    host.appendChild(this);
                    this._anchor = anchor;
                    this._fsHost = host;
                } else {
                    const anchor = this._anchor;
                    const slot = anchor && anchor.parentNode ? anchor.parentNode : document.getElementById('nex-log-viewer-panel');
                    if (slot) {
                        if (anchor && anchor.parentNode) slot.insertBefore(this, anchor);
                        else slot.appendChild(this);
                    }
                    if (anchor && anchor.parentNode) anchor.parentNode.removeChild(anchor);
                    if (this._fsHost && this._fsHost.parentNode) this._fsHost.parentNode.removeChild(this._fsHost);
                    this._anchor = null;
                    this._fsHost = null;
                }
            } finally {
                this._portaling = false;
            }
            this.state.fullscreen = on;
            this.classList.toggle('is-fullscreen', on);
            document.body.classList.toggle('nlp-fullscreen-open', on);
            const button = this.$('[data-act="toggle-fullscreen"]');
            if (button) button.textContent = on ? 'Exit Full Screen' : 'Full Screen';
        }

        handleKeydown(event) {
            const box = event.target;
            if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && box && box.matches && box.matches('[data-role="kw-spec"]') && this.contains(box)) {
                event.preventDefault();
                this.state.kw.text = box.value;
                this.applyKeywords();
                return;
            }
            if (event.key !== 'Escape' || !this.state.fullscreen || event.defaultPrevented) return;
            const compare = document.querySelector('#nex-compare-overlay');
            if (compare && !compare.classList.contains('is-hidden')) return;  // the Compare Viewer closes first
            const active = document.activeElement;
            if (active && (['INPUT', 'TEXTAREA', 'SELECT'].includes(active.tagName) || active.isContentEditable)) return;
            this.setFullscreen(false);
        }

        // ---- log list -------------------------------------------------

        isHidden(spec) { return this.state.hidden.has(spec); }

        visibleLogs() {
            const needle = this.state.filter.trim().toLowerCase();
            const pool = this.state.showHidden ? this.state.logs : this.state.logs.filter((log) => !this.isHidden(entryLogFolderSpec(log)));
            if (!needle) return pool;
            return pool.filter((log) => [log.display_path, log.rel_log, log.label, log.root_label].some((v) => String(v || '').toLowerCase().includes(needle)));
        }

        setFoldersHidden(specs, hide) {
            specs.forEach((spec) => { if (hide) this.state.hidden.add(spec); else this.state.hidden.delete(spec); });
            if (hide) {
                this.state.checked = new Set(Array.from(this.state.checked).filter((rel) => {
                    const log = this.state.logs.find((l) => l.rel_log === rel);
                    return !log || !specs.includes(entryLogFolderSpec(log));
                }));
            }
            saveHidden(this.state.hidden);
            this.renderList();
        }

        hideShown() {
            if (!this.state.filter.trim()) { this.notify('Type part of a folder name in the filter first, then Hide Shown.'); return; }
            const specs = new Set(this.visibleLogs().map((l) => entryLogFolderSpec(l)));
            this.bareVisible().forEach((f) => specs.add(f.folder));
            const fresh = Array.from(specs).filter((spec) => !this.isHidden(spec));
            if (!fresh.length) { this.notify('Nothing new to hide.'); return; }
            this.setFoldersHidden(fresh, true);
            this.notify('Hid ' + fresh.length + ' folder' + (fresh.length === 1 ? '' : 's') + '. Hidden (' + this.state.hidden.size + ') brings them back.');
        }

        bareVisible() {
            const needle = this.state.filter.trim().toLowerCase();
            return (this.state.unloggedFolders || []).filter((f) => (this.state.showHidden || !this.isHidden(f.folder))
                && (!needle || [f.display_path, f.folder, f.root_label].some((v) => String(v || '').toLowerCase().includes(needle))));
        }

        ensureListLoaded() {
            if (this.state.listLoading) return;
            if (!this.state.listLoadedAt || Date.now() - this.state.listLoadedAt > LIST_MAX_AGE_MS) this.refreshList();
        }

        async refreshList() {
            this.state.listLoading = true;
            try {
                const payload = await api('/list');
                this.state.logs = payload.logs || [];
                this.state.unloggedFolders = payload.unlogged_folders || [];
                this.state.roots = payload.roots || [];
                this.state.listError = '';
                this.state.listLoadedAt = Date.now();
                const known = new Set(this.state.logs.map((l) => l.rel_log));
                this.state.checked = new Set(Array.from(this.state.checked).filter((rel) => known.has(rel)));
                if (payload.backfill) this.applyBackfill(payload.backfill, false);
            } catch (error) {
                this.state.listError = 'Could not list logs: ' + error.message;
            }
            this.state.listLoading = false;
            this.renderList();
        }

        updateCheckedCount() {
            this.$('[data-role="checked-count"]').textContent = this.state.checked.size ? this.state.checked.size + ' checked' : '';
        }

        renderList() {
            const errorNode = this.$('[data-role="list-error"]');
            errorNode.hidden = !this.state.listError;
            errorNode.textContent = this.state.listError;
            const logs = this.visibleLogs();
            const roots = this.state.roots || [];
            const rowHtml = (log) => {
                const lock = lockLabel(log.lock);
                const missing = Number(log.previews_missing) || 0;
                const gone = Number(log.images_missing) || 0;
                const previewBadge = !log.images_present ? ''
                    : (missing > 0
                        ? `<span class="nlp-badge is-warn" title="${missing} of ${log.images_present} images have no fresh preview">${missing} no preview</span>`
                        : '<span class="nlp-badge is-ok" title="Every image has a fresh preview">previews ok</span>');
                const goneBadge = gone > 0
                    ? `<span class="nlp-badge is-warn" title="${gone} of this log's ${Number(log.entries_count) || 0} entries point to image files that are missing from disk (deleted or moved)">${gone} missing</span>` : '';
                const legacyBadge = log.chronological === false
                    ? '<span class="nlp-badge is-warn" title="Entries are newest-first or out of order; Fix Order rewrites them chronologically (a backup is kept)">legacy order</span>' : '';
                const folderSpec = entryLogFolderSpec(log);
                const hid = this.isHidden(folderSpec);
                return `
                    <div class="nlp-log${hid ? ' is-hidden-item' : ''}">
                        <label class="nlp-log-name" title="${escapeHtml(log.rel_log)}">
                            <input type="checkbox" data-log-check="${escapeHtml(log.rel_log)}"${this.state.checked.has(log.rel_log) ? ' checked' : ''}>
                            <span>${escapeHtml(log.display_path || log.rel_log)}</span>
                        </label>
                        <div class="nlp-log-badges">
                            <span class="nlp-badge">${Number(log.entries_count) || 0} img</span>
                            <span class="nlp-badge">${Number(log.models_count) || 0}m</span>
                            ${previewBadge}
                            ${goneBadge}
                            ${legacyBadge}
                            ${lock ? `<span class="nlp-badge is-lock" title="${escapeHtml(log.lock.detail)}">${escapeHtml(lock)}</span>` : ''}
                        </div>
                        <div class="nlp-log-actions">
                            <button type="button" class="nlp-mini" data-act="load-log" data-log="${escapeHtml(log.rel_log)}">Load</button>
                            <button type="button" class="nlp-mini" data-act="backfill-log" data-log="${escapeHtml(log.rel_log)}" title="Create previews for this log's folder">Previews</button>
                            ${gone > 0 ? `<button type="button" class="nlp-mini" data-act="clean-log" data-log="${escapeHtml(log.rel_log)}" title="Remove the ${gone} entries whose image is missing (a backup is kept)">Clean</button>` : ''}
                            ${log.chronological === false ? `<button type="button" class="nlp-mini" data-act="fix-open" data-log="${escapeHtml(log.rel_log)}" title="Rewrite this log in chronological order (a backup is kept)">Fix Order</button>` : ''}
                            <a class="nlp-mini" href="${escapeHtml(rawLogUrl(log.rel_log))}" target="_blank" rel="noopener">Raw</a>
                            <button type="button" class="nlp-mini" data-act="hide-folder" data-folder="${escapeHtml(folderSpec)}" title="${hid ? 'Show this folder in the list again' : 'Hide this folder (all its logs) from the list; files are not touched'}">${hid ? 'Unhide' : 'Hide'}</button>
                        </div>
                    </div>`;
            };
            const folderBar = (log, siblings, members) => {
                const spec = entryLogFolderSpec(log);
                const unlogged = Number(log.unlogged_images) || 0;
                const noPreview = Math.max(0, ...members.map((l) => Number(l.previews_missing) || 0));
                const gone = members.reduce((n, l) => n + (Number(l.images_missing) || 0), 0);
                const name = (log.rel_dir ? log.rel_dir.split('::').pop() : (log.root_label || 'outputs'));
                const lock = lockLabel(log.lock);
                return `
                    <div class="nlp-folderbar">
                        <div class="nlp-log-name" title="${escapeHtml(spec || name)}"><span>📁 ${escapeHtml(name)}</span></div>
                        <div class="nlp-log-badges">
                            <span class="nlp-badge">${siblings} log${siblings === 1 ? '' : 's'}</span>
                            ${unlogged > 0 ? `<span class="nlp-badge is-warn" title="${unlogged} image${unlogged === 1 ? '' : 's'} in this folder ${unlogged === 1 ? 'is' : 'are'} not in any log here">${unlogged} unlogged</span>` : ''}
                            ${noPreview > 0 ? `<span class="nlp-badge is-warn" title="${noPreview} images in this folder have no fresh preview">${noPreview} no preview</span>` : ''}
                            ${gone > 0 ? `<span class="nlp-badge is-warn" title="${gone} log entries in this folder point to image files that are missing from disk">${gone} missing entries</span>` : ''}
                            ${lock ? `<span class="nlp-badge is-lock" title="${escapeHtml(log.lock.detail)}">${escapeHtml(lock)}</span>` : ''}
                        </div>
                        <div class="nlp-log-actions">
                            <button type="button" class="nlp-mini" data-act="load-folder" data-folder="${escapeHtml(spec)}" title="Load every log in this folder">Load Folder</button>
                            <button type="button" class="nlp-mini" data-act="check-folder" data-folder="${escapeHtml(spec)}" title="Check every log in this folder">Check</button>
                            <button type="button" class="nlp-mini" data-act="hide-folder" data-folder="${escapeHtml(spec)}" title="Hide this folder from the list (files are not touched)">${this.isHidden(spec) ? 'Unhide' : 'Hide'}</button>
                            ${noPreview > 0 ? `<button type="button" class="nlp-mini" data-act="backfill-folder" data-folder="${escapeHtml(spec)}" title="Create the missing previews for this folder">Previews</button>` : ''}
                            ${gone > 0 ? `<button type="button" class="nlp-mini" data-act="clean-folder" data-folder="${escapeHtml(spec)}" title="Remove the entries whose image is missing, from every log in this folder (a backup is kept)">Clean Missing</button>` : ''}
                            ${unlogged > 0 ? `<button type="button" class="nlp-mini" data-act="sync-open" data-folder="${escapeHtml(spec)}" title="Add the ${unlogged} unlogged images to a log from their embedded metadata">Add Unlogged</button>` : ''}
                        </div>
                    </div>`;
            };
            const rowsHtml = (list, bares) => {
                const keyOf = (rel) => String(rel || '').split('::').pop();
                const pending = (bares || []).slice().sort((a, b) => (keyOf(b.folder) < keyOf(a.folder) ? -1 : (keyOf(b.folder) > keyOf(a.folder) ? 1 : 0)));
                const top = pending.filter((f) => keyOf(f.folder) === '');  // the folder itself: first
                const rest = pending.filter((f) => keyOf(f.folder) !== '');
                const counts = new Map();
                this.state.logs.forEach((l) => { const k = entryLogFolderSpec(l); counts.set(k, (counts.get(k) || 0) + 1); });
                const seen = new Set();
                const head = top.map(bareRow).join('');
                const atRoot = (log) => !keyOf(entryLogFolderSpec(log));
                const ordered = list.filter(atRoot).concat(list.filter((log) => !atRoot(log)));
                const body = ordered.map((log) => {
                    let before = '';
                    while (!atRoot(log) && rest.length && keyOf(rest[0].folder) > keyOf(log.rel_log)) before += bareRow(rest.shift());
                    const k = entryLogFolderSpec(log);
                    let bar = '';
                    if (!seen.has(k)) {
                        seen.add(k);
                        const members = this.state.logs.filter((l) => entryLogFolderSpec(l) === k);
                        if (members.length > 1 || members.some((l) => Number(l.unlogged_images) > 0 || Number(l.previews_missing) > 0 || Number(l.images_missing) > 0)) bar = folderBar(log, members.length, members);
                    }
                    return before + bar + rowHtml(log);
                }).join('');
                return head + body + rest.map(bareRow).join('');
            };
            const needle = this.state.filter.trim().toLowerCase();
            const bareFor = (rootId) => this.bareVisible().filter((f) => (f.root_id || 'main') === rootId);
            const bareRow = (folder) => {
                const lock = lockLabel(folder.lock);
                const count = Number(folder.images_count) || 0;
                const hid = this.isHidden(folder.folder);
                return `
                    <div class="nlp-log nlp-bare${hid ? ' is-hidden-item' : ''}">
                        <div class="nlp-log-name" title="${escapeHtml(folder.folder)}"><span>${escapeHtml(folder.display_path || folder.folder)}</span></div>
                        <div class="nlp-log-badges">
                            <span class="nlp-badge is-warn" title="${count} image${count === 1 ? '' : 's'} here, no log">${count} unlogged</span>
                            ${lock ? `<span class="nlp-badge is-lock" title="${escapeHtml(folder.lock.detail)}">${escapeHtml(lock)}</span>` : ''}
                        </div>
                        <div class="nlp-log-actions">
                            <button type="button" class="nlp-mini" data-act="sync-open" data-folder="${escapeHtml(folder.folder)}" title="Create a log for these images from their embedded metadata">Create Log</button>
                            <button type="button" class="nlp-mini" data-act="hide-folder" data-folder="${escapeHtml(folder.folder)}" title="${hid ? 'Show this folder again' : 'Hide this folder from the list (files are not touched)'}">${hid ? 'Unhide' : 'Hide'}</button>
                        </div>
                    </div>`;
            };
            let html;
            if (roots.length <= 1) {
                html = rowsHtml(logs, bareFor('main'));
            } else {
                html = groupLogsByRoot(logs, roots).map(({ root, logs: rows }) => {
                    const collapsed = this.state.collapsedRoots.has(root.id);
                    const total = Number(root.count) || 0;
                    const count = rows.length === total ? String(total) : rows.length + ' / ' + total;
                    const head = `<div class="nlp-root${root.exists === false || root.conflict ? ' is-offline' : ''}">
                        <button type="button" class="nlp-root-head" data-act="toggle-root" data-root="${escapeHtml(root.id)}" title="${escapeHtml(root.path)}"><span class="nlp-caret">${collapsed ? '▸' : '▾'}</span> ${escapeHtml(root.label)} <span class="nlp-muted">(${count})</span></button>
                        ${root.removable ? `<button type="button" class="nlp-root-x" data-act="remove-root" data-root="${escapeHtml(root.id)}" title="Remove from the workspace (the files stay on disk)">×</button>` : ''}
                    </div>`;
                    let body = '';
                    if (!collapsed) {
                        if (root.exists === false || root.conflict) body = `<p class="nlp-error nlp-root-note">${escapeHtml(root.error || 'Folder not found')}</p>`;
                        else body = rowsHtml(rows, bareFor(root.id))
                            || `<p class="nlp-muted nlp-root-note">${this.state.filter.trim() ? 'No logs match the filter.' : 'No logs found.'}</p>`;
                    }
                    return `<div class="nlp-rootgroup">${head}${body}</div>`;
                }).join('');
            }
            this.$('[data-role="list"]').innerHTML = html || `<p class="nlp-muted">${this.state.logs.length || (this.state.unloggedFolders || []).length ? 'No logs match the filter.' : 'No logs found in the outputs folder.'}</p>`;
            const hiddenBtn = this.$('[data-role="hidden-btn"]');
            if (hiddenBtn) hiddenBtn.textContent = (this.state.showHidden ? 'Hide hidden' : 'Hidden') + ' (' + this.state.hidden.size + ')';
            this.updateCheckedCount();
        }

        toggleRoot(id) {
            if (!id) return;
            if (this.state.collapsedRoots.has(id)) this.state.collapsedRoots.delete(id); else this.state.collapsedRoots.add(id);
            this.renderList();
        }

        // ---- workspace folders (add / browse / remove) ------------------

        openAddFolder() {
            const open = !this.state.addFolder.open;
            this.state.addFolder = Object.assign(this.state.addFolder, { open, error: '', busy: false, browse: open ? this.state.addFolder.browse : null });
            this.renderAddFolder();
        }

        renderAddFolder() {
            const node = this.$('[data-role="add-folder"]');
            const a = this.state.addFolder;
            node.hidden = !a.open;
            if (!a.open) { node.innerHTML = ''; return; }
            let browse = '';
            if (a.browse) {
                const b = a.browse;
                const up = b.parent ? `<button type="button" class="nlp-mini" data-act="af-go" data-path="${escapeHtml(b.parent)}">↑ Up</button>` : (b.path ? '<button type="button" class="nlp-mini" data-act="af-go" data-path="">↑ Places</button>' : '');
                const use = b.path ? `<button type="button" class="nlp-mini" data-act="af-use" data-path="${escapeHtml(b.path)}">Use this folder</button>` : '';
                browse = `<div class="nlp-browse">
                    <div class="nlp-browse-head">${up}${use}<span class="nlp-muted nlp-ellipsis" title="${escapeHtml(b.path || '')}">${escapeHtml(b.path || 'Places')}</span></div>
                    <div class="nlp-browse-list">${(b.dirs || []).map((d) => `<button type="button" class="nlp-browse-dir" data-act="af-go" data-path="${escapeHtml(d.path)}" title="${escapeHtml(d.path)}">📁 ${escapeHtml(d.name)}</button>`).join('') || '<p class="nlp-muted">No sub-folders.</p>'}</div>
                </div>`;
            }
            node.innerHTML = `
                <input type="text" data-role="af-path" placeholder="Full path of a folder of logs, e.g. D:\\Archive" value="${escapeHtml(a.path)}" autocomplete="off">
                <input type="text" data-role="af-label" placeholder="Label (optional)" value="${escapeHtml(a.label)}" autocomplete="off">
                <div class="nlp-af-actions">
                    <button type="button" class="nlp-btn nlp-primary" data-act="af-add"${a.busy ? ' disabled' : ''}>Add</button>
                    <button type="button" class="nlp-btn" data-act="af-browse"${a.picking ? ' disabled' : ''}>${a.picking ? 'Waiting for the dialog…' : 'Browse...'}</button>
                    <button type="button" class="nlp-btn" data-act="af-cancel">Cancel</button>
                </div>
                ${a.error ? `<p class="nlp-error">${escapeHtml(a.error)}</p>` : ''}
                ${browse}`;
        }

        /** The computer's own folder dialog when this server can show one; otherwise the in-page folder list. */
        async pickFolder() {
            const a = this.state.addFolder;
            const typed = a.path.trim();
            if (a.picking) return;
            a.picking = true; a.error = '';
            this.renderAddFolder();
            let fallback = false;
            try {
                const out = await postJson('/pick-folder', { initial: typed });
                if (!out.available) fallback = true;
                else if (out.path) { a.path = out.path; a.browse = null; }
            } catch (error) {
                fallback = true;  // not the local computer, or no dialog: the list below still works
            }
            a.picking = false;
            if (fallback) { await this.browseFolders(typed); return; }
            this.renderAddFolder();
        }

        async browseFolders(path) {
            const a = this.state.addFolder;
            try {
                a.browse = await api('/browse' + (path ? '?path=' + encodeURIComponent(path) : ''));
                a.error = '';
            } catch (error) {
                a.error = 'Could not browse "' + path + '": ' + error.message;
                if (path) {  // a mistyped path must not strand the user: fall back to the quick-start places
                    try { a.browse = await api('/browse'); } catch (ignored) { /* the error above stands */ }
                }
            }
            this.renderAddFolder();
        }

        async addFolder() {
            const a = this.state.addFolder;
            const path = a.path.trim();
            if (!path) { a.error = 'Enter or browse to a folder first.'; this.renderAddFolder(); return; }
            a.busy = true; a.error = ''; this.renderAddFolder();
            try {
                await postJson('/roots', { path, label: a.label.trim() });
                this.state.addFolder = { open: false, path: '', label: '', error: '', busy: false, browse: null };
                this.renderAddFolder();
                this.notify('Folder added to the workspace.');
                await this.refreshList();
            } catch (error) {
                a.busy = false; a.error = error.message;
                this.renderAddFolder();
            }
        }

        async removeRoot(id) {
            if (!id || id === 'main') return;
            try {
                await api('/roots/' + encodeURIComponent(id), { method: 'DELETE' });
            } catch (error) {
                this.notify('Could not remove the folder: ' + error.message);
                return;
            }
            const mine = (rel) => String(rel || '').startsWith(id + '::');
            this.state.checked = new Set(Array.from(this.state.checked).filter((rel) => !mine(rel)));
            this.state.collapsedRoots.delete(id);
            if (this.state.loadedLogs.some(mine)) {
                this.state.loadedLogs = this.state.loadedLogs.filter((rel) => !mine(rel));
                this.state.entries = this.state.entries.filter((e) => !mine(e.source_log));
                this.state.compare = this.state.compare.filter((key) => this.state.entries.some((e) => e._key === key));
                this.renderResolutionOptions();
                this.renderGallery();
            }
            this.notify('Removed from the workspace. The files on disk are untouched.');
            await this.refreshList();
        }

        // ---- clean missing ----------------------------------------------

        logName(rel) {
            const log = this.state.logs.find((l) => l.rel_log === rel);
            if (!log) return rel;
            return ((this.state.roots || []).length > 1 && log.root_label ? log.root_label + ' / ' : '') + (log.display_path || rel);
        }

        async startClean(rels) {
            try {
                const out = await postJson('/clean-missing', { logs: rels, dry_run: true });
                this.state.cleanPlan = { results: out.results || [], totals: out.totals || {}, orphans: false, busy: false, error: '' };
            } catch (error) {
                this.state.cleanPlan = null;
                this.notify('Could not check the logs: ' + error.message);
            }
            this.renderClean();
        }

        renderClean() {
            const node = this.$('[data-role="clean"]');
            const plan = this.state.cleanPlan;
            node.hidden = !plan;
            if (!plan) { node.innerHTML = ''; return; }
            if (plan.done) {
                const rows = (plan.done.results || []).filter((r) => r.rewritten || r.orphan_previews_removed);
                const t = plan.done.totals || {};
                node.innerHTML = `
                    <strong>Cleaned ${rows.length} log${rows.length === 1 ? '' : 's'}</strong>
                    <p class="nlp-muted">Removed ${Number(t.removed) || 0} entries, kept ${Number(t.kept) || 0}${t.orphan_previews_removed ? '; deleted ' + t.orphan_previews_removed + ' orphan previews' : ''}.</p>
                    <ul class="nlp-clean-list">${rows.map((r) => `<li>${escapeHtml(this.logName(r.rel_log))}: ${r.removed} removed${r.backup ? ' · backup <code>' + escapeHtml(r.backup) + '</code>' : ''}</li>`).join('')}</ul>
                    <div class="nlp-af-actions"><button type="button" class="nlp-btn" data-act="clean-close">Close</button></div>`;
                return;
            }
            const results = plan.results || [];
            const orphanCount = results.filter((r) => !r.locked).reduce((n, r) => n + (Number(r.orphan_previews) || 0), 0);
            const doable = results.filter((r) => !r.locked && (r.removed > 0 || (plan.orphans && r.orphan_previews > 0)));
            const lines = results.map((r) => {
                const name = escapeHtml(this.logName(r.rel_log));
                if (r.locked) return `<li><span class="nlp-warn">${name}: in use, skipped</span> <span class="nlp-muted">${escapeHtml((r.lock && r.lock.detail) || '')}</span></li>`;
                if (!r.removed) return `<li>${name}: <span class="nlp-muted">nothing to remove</span></li>`;
                const extra = [];
                if (r.kept === 0) extra.push('<span class="nlp-warn">leaves an empty log</span>');
                if (r.cross_folder_missing > 0) extra.push(`<span class="nlp-muted">${r.cross_folder_missing} point outside this folder (merged log)</span>`);
                return `<li>${name}: ${r.removed} missing to remove, ${r.kept} kept ${extra.join(' · ')}</li>`;
            }).join('');
            node.innerHTML = `
                <strong>Clean missing entries</strong>
                <ul class="nlp-clean-list">${lines}</ul>
                <p class="nlp-muted">The original of each cleaned log is saved beside it as <code>log.html.bak</code> first. Image files are never touched.</p>
                ${orphanCount > 0 ? `<label class="nlp-check"><input type="checkbox" data-role="clean-orphans"${plan.orphans ? ' checked' : ''}> Also remove ${orphanCount} orphan preview file${orphanCount === 1 ? '' : 's'}</label>` : ''}
                ${plan.error ? `<p class="nlp-error">${escapeHtml(plan.error)}</p>` : ''}
                <div class="nlp-af-actions">
                    <button type="button" class="nlp-btn nlp-primary" data-act="clean-confirm"${doable.length && !plan.busy ? '' : ' disabled'}>Clean ${doable.length} log${doable.length === 1 ? '' : 's'}</button>
                    <button type="button" class="nlp-btn" data-act="clean-cancel">Cancel</button>
                </div>`;
        }

        async confirmClean() {
            const plan = this.state.cleanPlan;
            if (!plan || plan.done || plan.busy) return;
            const targets = (plan.results || []).filter((r) => !r.locked && (r.removed > 0 || (plan.orphans && r.orphan_previews > 0))).map((r) => r.rel_log);
            if (!targets.length) return;
            plan.busy = true; plan.error = '';
            this.renderClean();
            try {
                const out = await postJson('/clean-missing', { logs: targets, dry_run: false, clean_orphan_previews: !!plan.orphans, create_backup: true });
                this.state.cleanPlan = { done: out };
                this.renderClean();
                await this.refreshList();
                const cleaned = new Set((out.results || []).filter((r) => r.rewritten).map((r) => r.rel_log));
                if (this.state.loadedLogs.some((rel) => cleaned.has(rel))) await this.loadLogs(this.state.loadedLogs, true);
            } catch (error) {
                plan.busy = false; plan.error = error.message;
                this.renderClean();
            }
        }

        // ---- add unlogged images / create log ---------------------------------

        folderName(spec) {
            const bare = (this.state.unloggedFolders || []).find((f) => f.folder === spec);
            if (bare) return bare.display_path || spec;
            const log = this.state.logs.find((l) => entryLogFolderSpec(l) === spec);
            return log ? (log.display_path || spec) : (spec || 'outputs');
        }

        async startSync(folder) {
            this.state.syncPlan = { folder, targetLog: null, includeNoMeta: false, previews: true, plan: null, busy: true, error: '' };
            this.renderSync();
            await this.rerunSync({});
        }

        async rerunSync(change) {
            const sp = this.state.syncPlan;
            if (!sp || sp.done) return;
            if (change.includeNoMeta !== undefined) sp.includeNoMeta = !!change.includeNoMeta;
            if (change.targetLog !== undefined) sp.targetLog = change.targetLog;
            sp.busy = true; sp.error = '';
            this.renderSync();
            try {
                sp.plan = await postJson('/sync-unlogged', { folder: sp.folder, target_log: sp.targetLog, dry_run: true, include_no_metadata: sp.includeNoMeta, create_backup: true });
            } catch (error) {
                sp.error = error.message;
            }
            sp.busy = false;
            this.renderSync();
        }

        renderSync() {
            const node = this.$('[data-role="sync"]');
            const sp = this.state.syncPlan;
            node.hidden = !sp;
            if (!sp) { node.innerHTML = ''; return; }
            if (sp.done) {
                const d = sp.done;
                node.innerHTML = `
                    <strong>${d.mode === 'create' ? 'Log created' : 'Log updated'}</strong>
                    <p class="nlp-muted">Added ${Number(d.to_add) || 0} entr${Number(d.to_add) === 1 ? 'y' : 'ies'} to <code>${escapeHtml(this.logName(d.rel_log) || d.rel_log || '')}</code>${d.backup ? ' · backup <code>' + escapeHtml(d.backup) + '</code>' : ''}.</p>
                    <div class="nlp-af-actions"><button type="button" class="nlp-btn" data-act="sync-close">Close</button></div>`;
                return;
            }
            const plan = sp.plan;
            let body = '';
            if (plan) {
                const available = plan.available_logs || [];
                const names = available.map((rel) => rel.split('/').pop());
                const picker = available.length > 1
                    ? `<label>Destination <select data-role="sync-target">
                          <option value=""${!sp.targetLog ? ' selected' : ''}>Choose a log…</option>
                          ${available.map((rel, i) => `<option value="${escapeHtml(rel)}"${sp.targetLog === rel ? ' selected' : ''}>Add into ${escapeHtml(names[i])}</option>`).join('')}
                          <option value="__new__"${sp.targetLog === '__new__' ? ' selected' : ''}>Create a new log file</option>
                       </select></label>` : '';
                const where = plan.target_log ? plan.target_log.split('/').pop() : '';
                const modeLine = plan.mode === 'create' ? `Create new <code>${escapeHtml(where || 'log.html')}</code>`
                    : (plan.mode === 'append' ? `Add into <code>${escapeHtml(where)}</code>` : 'Several logs here: choose where to add');
                const without = Number(plan.without_metadata) || 0;
                const skipped = (plan.skipped_files || []).slice(0, 5).map((n) => escapeHtml(n)).join(', ');
                body = `
                    <p>${modeLine}</p>
                    ${picker}
                    <p class="nlp-muted">${Number(plan.with_metadata) || 0} with metadata${without ? ' · ' + without + ' without metadata' + (!sp.includeNoMeta && skipped ? ' (skipped: ' + skipped + (without > 5 ? ', …' : '') + ')' : '') : ''}</p>
                    ${without ? `<label class="nlp-check"><input type="checkbox" data-role="sync-no-meta"${sp.includeNoMeta ? ' checked' : ''}> Include ${without} image${without === 1 ? '' : 's'} without metadata (minimal entries)</label>` : ''}
                    <label class="nlp-check"><input type="checkbox" data-role="sync-previews"${sp.previews ? ' checked' : ''}> Also create previews right after</label>
                    ${plan.mode === 'append' ? '<p class="nlp-muted">The original log is saved beside it as <code>.bak</code> first. Image files are never touched.</p>' : ''}
                    ${plan.locked ? `<p class="nlp-warn">In use, cannot change: ${escapeHtml((plan.lock && plan.lock.detail) || '')}</p>` : ''}`;
            }
            const can = !!(plan && plan.can_apply && !sp.busy);
            const label = plan && plan.mode === 'create' ? 'Create log' : 'Add ' + (plan ? Number(plan.to_add) || 0 : 0) + ' entries';
            node.innerHTML = `
                <strong>${plan && plan.mode === 'create' ? 'Create log from images' : 'Add unlogged images'}</strong>
                <p class="nlp-muted nlp-ellipsis" title="${escapeHtml(sp.folder)}">${escapeHtml(this.folderName(sp.folder))}</p>
                ${sp.busy && !plan ? '<p class="nlp-muted">Checking the images…</p>' : body}
                ${plan && !plan.to_add && !sp.busy && plan.mode !== 'choose' ? '<p class="nlp-muted">Nothing to add.</p>' : ''}
                ${sp.error ? `<p class="nlp-error">${escapeHtml(sp.error)}</p>` : ''}
                <div class="nlp-af-actions">
                    <button type="button" class="nlp-btn nlp-primary" data-act="sync-confirm"${can ? '' : ' disabled'}>${escapeHtml(label)}</button>
                    <button type="button" class="nlp-btn" data-act="sync-cancel">Cancel</button>
                </div>`;
        }

        async confirmSync() {
            const sp = this.state.syncPlan;
            if (!sp || sp.done || sp.busy || !sp.plan || !sp.plan.can_apply) return;
            sp.busy = true; sp.error = '';
            this.renderSync();
            try {
                const out = await postJson('/sync-unlogged', { folder: sp.folder, target_log: sp.targetLog, dry_run: false, include_no_metadata: sp.includeNoMeta, create_backup: true });
                sp.busy = false;
                sp.done = out;
                this.renderSync();
                await this.refreshList();
                if (out.rel_log && this.state.loadedLogs.includes(out.rel_log)) await this.loadLogs(this.state.loadedLogs, true);
                if (sp.previews && out.rel_log) await this.startBackfill([out.rel_log]);
            } catch (error) {
                sp.busy = false; sp.error = error.message;
                this.renderSync();
            }
        }

        // ---- fix chronological order ------------------------------------------

        async startFix(rels) {
            try {
                const out = await postJson('/fix-chronological', { logs: rels, dry_run: true });
                this.state.fixPlan = { results: out.results || [], totals: out.totals || {}, busy: false, error: '' };
            } catch (error) {
                this.state.fixPlan = null;
                this.notify('Could not check the log: ' + error.message);
            }
            this.renderFix();
        }

        renderFix() {
            const node = this.$('[data-role="fix"]');
            const plan = this.state.fixPlan;
            node.hidden = !plan;
            if (!plan) { node.innerHTML = ''; return; }
            if (plan.done) {
                const rows = (plan.done.results || []).filter((r) => r.rewritten);
                node.innerHTML = `
                    <strong>Fixed ${rows.length} log${rows.length === 1 ? '' : 's'}</strong>
                    <ul class="nlp-clean-list">${rows.map((r) => `<li>${escapeHtml(this.logName(r.rel_log))}: ${Number(r.entries_count) || 0} entries in order${r.backup ? ' · backup <code>' + escapeHtml(r.backup) + '</code>' : ''}</li>`).join('') || '<li class="nlp-muted">Nothing needed fixing.</li>'}</ul>
                    <div class="nlp-af-actions"><button type="button" class="nlp-btn" data-act="fix-close">Close</button></div>`;
                return;
            }
            const results = plan.results || [];
            const doable = results.filter((r) => r.can_fix);
            const lines = results.map((r) => {
                const name = escapeHtml(this.logName(r.rel_log));
                if (r.locked) return `<li><span class="nlp-warn">${name}: in use, skipped</span> <span class="nlp-muted">${escapeHtml((r.lock && r.lock.detail) || '')}</span></li>`;
                if (!r.needs_fix) return `<li>${name}: <span class="nlp-muted">already in order</span></li>`;
                return `<li>${name}: ${Number(r.entries_count) || 0} entries will be put in chronological order</li>`;
            }).join('');
            node.innerHTML = `
                <strong>Fix log order</strong>
                <ul class="nlp-clean-list">${lines}</ul>
                <p class="nlp-muted">The original is saved beside the log as <code>.bak</code> first. Images and previews are never touched.</p>
                ${plan.error ? `<p class="nlp-error">${escapeHtml(plan.error)}</p>` : ''}
                <div class="nlp-af-actions">
                    <button type="button" class="nlp-btn nlp-primary" data-act="fix-confirm"${doable.length && !plan.busy ? '' : ' disabled'}>Fix ${doable.length} log${doable.length === 1 ? '' : 's'}</button>
                    <button type="button" class="nlp-btn" data-act="fix-cancel">Cancel</button>
                </div>`;
        }

        async confirmFix() {
            const plan = this.state.fixPlan;
            if (!plan || plan.done || plan.busy) return;
            const targets = (plan.results || []).filter((r) => r.can_fix).map((r) => r.rel_log);
            if (!targets.length) return;
            plan.busy = true; plan.error = '';
            this.renderFix();
            try {
                const out = await postJson('/fix-chronological', { logs: targets, dry_run: false, create_backup: true });
                this.state.fixPlan = { done: out };
                this.renderFix();
                await this.refreshList();
                const fixed = new Set((out.results || []).filter((r) => r.rewritten).map((r) => r.rel_log));
                if (this.state.loadedLogs.some((rel) => fixed.has(rel))) await this.loadLogs(this.state.loadedLogs, true);
            } catch (error) {
                plan.busy = false; plan.error = error.message;
                this.renderFix();
            }
        }

        // ---- backfill -------------------------------------------------

        async startBackfill(targets) {
            if (!targets.length) { this.notify('Check at least one log first.'); return; }
            try {
                const snapshot = await postJson('/backfill', { targets, force: false });
                if (snapshot.already_running) this.notify('A preview run is already in progress.');
                this.applyBackfill(snapshot, false);
                this.pollBackfill();
            } catch (error) {
                this.notify('Could not start previews: ' + error.message);
            }
        }

        async cancelBackfill() {
            try {
                const result = await postJson('/backfill/cancel', {});
                this.applyBackfill(result.status, false);
            } catch (error) {
                this.notify('Could not cancel: ' + error.message);
            }
        }

        pollBackfill() {
            window.clearInterval(this.pollTimer);
            this.pollTimer = window.setInterval(async () => {
                try {
                    this.applyBackfill(await api('/backfill/status'), true);
                } catch (error) {
                    window.clearInterval(this.pollTimer);
                }
            }, POLL_MS);
        }

        applyBackfill(status, polled) {
            const previous = this.state.backfill && this.state.backfill.state;
            this.state.backfill = status || { state: 'idle' };
            const current = this.state.backfill.state;
            this.renderBackfill();
            if (current === 'running') {
                if (!this.pollTimer || !polled) this.pollBackfill();
                return;
            }
            window.clearInterval(this.pollTimer);
            this.pollTimer = null;
            if (previous === 'running' && (current === 'completed' || current === 'cancelled' || current === 'error')) {
                this.state.cacheBuster = String(Date.now());
                this.refreshList();
                if (this.state.loadedLogs.length) this.loadLogs(this.state.loadedLogs, true);
            }
        }

        renderBackfill() {
            const node = this.$('[data-role="backfill"]');
            const s = this.state.backfill || {};
            const state = s.state || 'idle';
            if (state === 'idle') { node.hidden = true; node.innerHTML = ''; return; }
            node.hidden = false;
            const total = Number(s.total) || 0;
            const done = Number(s.done) || 0;
            const pct = total ? Math.min(100, Math.round((done / total) * 100)) : (state === 'completed' ? 100 : 0);
            const where = [s.current_folder, s.current_file].filter(Boolean).join('/');
            const errors = Array.isArray(s.errors) && s.errors.length
                ? `<div class="nlp-error" title="${escapeHtml(s.errors.join('\n'))}">${escapeHtml(s.errors[0])}${s.errors.length > 1 ? ' (+' + (s.errors.length - 1) + ' more)' : ''}</div>` : '';
            node.innerHTML = `
                <div class="nlp-progress"><div class="nlp-progress-bar" style="width:${pct}%"></div></div>
                <div class="nlp-backfill-line">
                    <strong>${escapeHtml(state)}</strong> ${done} / ${total}
                    <span class="nlp-muted">created ${Number(s.created) || 0} · skipped ${Number(s.skipped) || 0} · failed ${Number(s.failed) || 0}</span>
                    ${state === 'running' ? `<button type="button" class="nlp-mini" data-act="cancel-backfill"${s.cancel_requested ? ' disabled' : ''}>${s.cancel_requested ? 'Cancelling' : 'Cancel'}</button>` : ''}
                </div>
                ${where && state === 'running' ? `<div class="nlp-muted nlp-ellipsis" title="${escapeHtml(where)}">${escapeHtml(where)}</div>` : ''}
                ${errors}`;
        }

        // ---- gallery --------------------------------------------------

        async loadLogs(rels, keepCompare) {
            if (!rels.length) { this.notify('Check at least one log first.'); return; }
            this.state.loading = true;
            this.state.galleryError = '';
            this.renderGallery();
            try {
                const payload = await postJson('/entries', { logs: rels, preserve_order: true, probe_headers: true });
                this.state.entries = (payload.entries || []).map((entry, index) => Object.assign(entry, { _key: String(index) }));
                this.state.resolutions = payload.resolutions || [];
                this.state.loadedLogs = (payload.logs || []).map((l) => l.rel_log);
                if (!keepCompare) this.state.compare = [];
                else this.state.compare = this.state.compare.filter((key) => this.state.entries.some((e) => e._key === key));
                if (!this.state.resolutions.some((r) => r.key === this.state.resolution)) this.state.resolution = 'all';
            } catch (error) {
                this.state.galleryError = 'Could not load logs: ' + error.message;
            }
            this.state.loading = false;
            this.renderResolutionOptions();
            this.renderGallery();
        }

        // ---- keywords --------------------------------------------------

        kwMatch(entry) {
            const keys = this.state.kw.keys;
            if (!this._kwCache || this._kwCache.keys !== keys) this._kwCache = { keys, map: new WeakMap() };
            let m = this._kwCache.map.get(entry);
            if (!m) { m = matchEntryKeywords(entry, keys); this._kwCache.map.set(entry, m); }
            return m;
        }

        applyKeywords() {
            const kw = this.state.kw;
            const box = this.$('[data-role="kw-spec"]');
            if (box) kw.text = box.value;
            kw.keys = parseKeywordSpec(kw.text);
            kw.pill = null;
            if (kw.keys.length && this.state.sort === 'log') {
                this.state.sort = 'keywords';
                const select = this.$('[data-role="sort"]');
                if (select) select.value = 'keywords';
            }
            this.afterKeywordChange();
        }

        clearKeywords() {
            const kw = this.state.kw;
            Object.assign(kw, { text: '', keys: [], pill: null, onlyMatched: false });
            const box = this.$('[data-role="kw-spec"]');
            if (box) box.value = '';
            if (this.state.sort === 'keywords') {
                this.state.sort = 'log';
                const select = this.$('[data-role="sort"]');
                if (select) select.value = 'log';
            }
            this.afterKeywordChange();
        }

        clickKeywordPill(keyIndex, bucketIndex) {
            const kw = this.state.kw;
            if (keyIndex === undefined || keyIndex === '' || keyIndex === null) { kw.pill = null; this.afterKeywordChange(); return; }
            const pill = { keyIndex: Number(keyIndex), bucketIndex: Number(bucketIndex) };
            kw.pill = kw.pill && kw.pill.keyIndex === pill.keyIndex && kw.pill.bucketIndex === pill.bucketIndex ? null : pill;
            this.afterKeywordChange();
        }

        afterKeywordChange() {
            this.renderKeywordPanel();
            const keys = this.resolutionBuckets().map((r) => r.key);
            if (this.state.resolution !== 'all' && !keys.includes(this.state.resolution)) this.state.resolution = 'all';
            this.renderResolutionOptions();
            this.renderGallery();
        }

        renderKeywordPanel() {
            const kw = this.state.kw;
            const panel = this.$('[data-role="kw-panel"]');
            if (!panel) return;
            panel.hidden = !kw.open;
            const button = this.$('[data-role="kw-btn"]');
            if (button) button.textContent = kw.keys.length ? 'Keywords (' + kw.keys.length + ')' : 'Keywords';
            const mode = this.$('[data-role="kw-match-mode"]');
            if (mode) { mode.hidden = kw.keys.length < 2; mode.value = kw.matchMode; }
            const only = this.$('[data-role="kw-only-matched"]');
            if (only) only.checked = kw.onlyMatched;
            const bar = this.$('[data-role="kw-pills"]');
            if (!bar) return;
            if (!kw.keys.length || !this.state.entries.length) { bar.innerHTML = ''; return; }
            const model = keywordPillModel(this.keywordPool(), kw.keys, (entry) => this.kwMatch(entry));
            const active = (keyIndex, bucketIndex) => !!kw.pill && kw.pill.keyIndex === keyIndex && kw.pill.bucketIndex === bucketIndex;
            const pill = (label, count, keyIndex, bucketIndex, on) => `<button type="button" class="nlp-kw-pill${on ? ' is-active' : ''}" data-act="kw-pill" data-key-index="${keyIndex}" data-bucket-index="${bucketIndex}">${escapeHtml(label)} (${count})</button>`;
            bar.innerHTML = [pill('All', model.total, '', '', !kw.pill)]
                .concat(model.pills.map((p) => pill(p.label, p.count, p.keyIndex, p.bucketIndex, active(p.keyIndex, p.bucketIndex))))
                .concat(kw.onlyMatched ? [] : [pill('Unmatched', model.unmatched, -1, -1, active(-1, -1))]).join('');
        }

        basePool() {
            return this.state.hideMissing ? this.state.entries.filter((entry) => entry.image_exists !== false && entry.preview_url) : this.state.entries;
        }

        /** Hide missing + Only matched, without the clicked pill: what the pill counts describe. */
        keywordPool() {
            const kw = this.state.kw;
            if (!kw.keys.length) return this.basePool();
            return filterEntriesByKeywords(this.basePool(), kw.keys, { onlyMatched: kw.onlyMatched, matchMode: kw.matchMode, matcher: (e) => this.kwMatch(e) });
        }

        poolEntries() {
            const kw = this.state.kw;
            if (!kw.keys.length) return this.basePool();
            return filterEntriesByKeywords(this.basePool(), kw.keys, { onlyMatched: kw.onlyMatched, matchMode: kw.matchMode, activePill: kw.pill, matcher: (e) => this.kwMatch(e) });
        }

        resolutionBuckets() {
            return this.state.hideMissing || this.state.kw.keys.length ? computeResolutions(this.poolEntries()) : this.state.resolutions;
        }

        renderResolutionOptions() {
            const select = this.$('[data-role="resolution"]');
            const options = ['<option value="all">All sizes (' + this.poolEntries().length + ')</option>'].concat(
                this.resolutionBuckets().map((r) => `<option value="${escapeHtml(r.key)}">${escapeHtml(r.key === 'unknown' ? 'Unknown' : r.width + '×' + r.height)} (${r.count})</option>`));
            select.innerHTML = options.join('');
            select.value = this.state.resolution;
        }

        visibleEntries() {
            return sortEntries(filterByResolution(this.poolEntries(), this.state.resolution), this.state.sort, this.state.reverse, this.state.kw.keys);
        }

        applyGalleryStyle() {
            const gallery = this.$('[data-role="gallery"]');
            if (gallery) gallery.style.setProperty('--nlp-card-size', this.state.size + 'px');
        }

        cardHtml(entry, ctx) {
            const s = this.state;
            const dims = dimsText(entry);
            const compareIndex = s.compare.indexOf(entry._key);
            const src = previewSrc(entry, s.cacheBuster);
            let mediaStyle = '';
            let cardStyle = '';
            if (s.layout === 'natural' && posInt(entry.width) && posInt(entry.height)) mediaStyle = `aspect-ratio:${posInt(entry.width)} / ${posInt(entry.height)}`;
            if (s.layout === 'same-scale') {
                const width = sameScaleWidth(entry, ctx.scale, SAME_SCALE_MAX_CARD);
                cardStyle = `width:${width}px`;
                mediaStyle = posInt(entry.width) && posInt(entry.height) ? `aspect-ratio:${posInt(entry.width)} / ${posInt(entry.height)}` : 'aspect-ratio:1 / 1';
            }
            const caps = [];
            if (s.kw.keys.length) {
                const tags = this.kwMatch(entry).labels.filter(Boolean);
                if (tags.length) caps.push(`<div class="nlp-kw-tags">${tags.map((t) => `<span class="nlp-kw-tag">${escapeHtml(t)}</span>`).join('')}</div>`);
            }
            if (s.captions.model && entry.model) caps.push(`<div class="nlp-cap nlp-cap-model">${escapeHtml(entry.model)}</div>`);
            if (s.captions.prompt && entry.prompt) caps.push(`<div class="nlp-cap nlp-cap-prompt" title="${escapeHtml(entry.prompt)}">${escapeHtml(entry.prompt)}</div>`);
            if (s.captions.filename) caps.push(`<div class="nlp-cap">${escapeHtml(entry.filename)}</div>`);
            if (s.captions.source) caps.push(`<div class="nlp-cap nlp-muted">${escapeHtml(entry.source_display || entry.source_log)}</div>`);
            const media = src
                ? `<img loading="lazy" src="${escapeHtml(src)}" alt="${escapeHtml(entry.filename)}" draggable="false">`
                : '<div class="nlp-missing">Image missing</div>';
            const actions = src
                ? `<button type="button" class="nlp-mini" data-act="compare">${compareIndex >= 0 ? 'Uncompare' : 'Compare'}</button>
                   <a class="nlp-mini" href="${escapeHtml(entry.full_url)}" target="_blank" rel="noopener">Open Full</a>
                   <button type="button" class="nlp-mini" data-act="stage" data-path="${escapeHtml(entry.image_rel)}">Stage</button>`
                : '';
            return `
                <div class="nlp-card${compareIndex >= 0 ? ' is-compared' : ''}" data-key="${escapeHtml(entry._key)}" style="${cardStyle}">
                    <div class="nlp-media" style="${mediaStyle}">
                        ${media}
                        ${dims ? `<span class="nlp-dims">${escapeHtml(dims)}</span>` : ''}
                        ${src ? `<span class="nlp-ptag${entry.has_preview ? ' is-preview' : ''}">${entry.has_preview ? 'PREVIEW' : 'FULL'}</span>` : ''}
                        ${compareIndex >= 0 ? `<span class="nlp-cbadge">C${compareIndex + 1}</span>` : ''}
                    </div>
                    ${caps.length ? `<div class="nlp-caps">${caps.join('')}</div>` : ''}
                    <div class="nlp-actions">${actions}</div>
                </div>`;
        }

        renderGallery() {
            const s = this.state;
            const gallery = this.$('[data-role="gallery"]');
            const entries = this.visibleEntries();
            gallery.className = 'nlp-gallery is-' + s.layout;
            this.applyGalleryStyle();
            const scale = s.layout === 'same-scale' ? effectiveSameScale(entries, s.scale / 100, SAME_SCALE_MAX_CARD) : 0;
            let html = '';
            if (s.loading) html = '<p class="nlp-muted">Loading logs…</p>';
            else if (s.galleryError) html = `<p class="nlp-error">${escapeHtml(s.galleryError)}</p>`;
            else if (!s.entries.length) html = '<p class="nlp-muted">Check one or more logs, then press Load Checked Logs.</p>';
            else if (!entries.length) html = `<p class="nlp-muted">${s.hideMissing && !this.basePool().length ? 'Every image in these logs is missing.' : (this.poolEntries().length ? 'No images match the size filter.' : 'No images match the keywords.')}</p>`;
            else {
                html = groupEntries(entries, s.group, s.kw.keys).map((group) => `
                    ${group.label ? `<h4 class="nlp-group-title">${escapeHtml(group.label)} <span class="nlp-muted">${group.entries.length}</span></h4>` : ''}
                    <div class="nlp-cards">${group.entries.map((entry) => this.cardHtml(entry, { scale })).join('')}</div>`).join('');
            }
            gallery.innerHTML = html;
            const count = this.$('[data-role="loaded-count"]');
            const pool = this.poolEntries().length;
            const base = this.basePool().length;
            const hidden = s.entries.length - base;
            const filtered = base - pool;
            count.textContent = s.entries.length ? entries.length + ' / ' + pool + ' images · ' + s.loadedLogs.length + ' logs' + (hidden > 0 ? ' · ' + hidden + ' missing hidden' : '') + (filtered > 0 ? ' · ' + filtered + ' filtered' : '') : '';
            this.renderKeywordPanel();
            const button = this.$('[data-role="compare-btn"]');
            button.textContent = 'Compare (' + s.compare.length + '/' + MAX_COMPARE + ')';
            button.disabled = s.compare.length === 0;
        }

        // ---- compare / stage -----------------------------------------

        toggleCompare(key) {
            const s = this.state;
            const entry = s.entries.find((e) => e._key === key);
            if (!entry || !entry.preview_url) return;
            const at = s.compare.indexOf(key);
            if (at >= 0) s.compare.splice(at, 1);
            else if (s.compare.length >= MAX_COMPARE) { this.notify('Compare holds up to 4 images'); return; }
            else s.compare.push(key);
            this.renderGallery();
        }

        openCompare() {
            const items = this.state.compare
                .map((key) => this.state.entries.find((e) => e._key === key))
                .filter(Boolean)
                .map((entry) => compareItemFor(entry, this.state.cacheBuster));
            if (!items.length) return;
            window.dispatchEvent(new CustomEvent('nex-compare:open', { detail: { items } }));
        }

        async stageEntry(button) {
            const path = button.dataset.path;
            if (!path) return;
            const label = button.textContent;
            button.disabled = true;
            try {
                await postJson('/stage', { path });
                button.textContent = 'Staged!';
                const refresh = document.querySelector('#staging-panel-refresh');
                if (refresh) refresh.click();
            } catch (error) {
                button.textContent = 'Failed';
                this.notify('Could not stage: ' + error.message);
            }
            window.setTimeout(() => { button.textContent = label; button.disabled = false; }, 1500);
        }
    }

    if (!customElements.get('nex-log-panel')) {
        customElements.define('nex-log-panel', NexLogPanel);
    }
})();
