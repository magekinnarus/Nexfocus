(function () {
    'use strict';

    // ------------------------------------------------------------------
    // Pure helpers (also exercised headlessly by the verification script)
    // ------------------------------------------------------------------

    /** Locate the active tag fragment before the caret. Returns {start, text}. */
    function extractFragment(text, caret) {
        text = String(text || '');
        let start = caret;
        while (start > 0) {
            const ch = text[start - 1];
            if (ch === ',' || ch === '|' || ch === '\n') break;
            if (ch === '[' && text[start - 2] === '[') break;
            start -= 1;
        }
        let s = start;
        while (s < caret && (text[s] === ' ' || text[s] === '\t' || text[s] === '(')) s += 1;
        return { start: s, text: text.slice(s, caret) };
    }

    /** True when the fragment should not open suggestions. */
    function fragmentRejected(fragText) {
        if (!fragText || fragText.trim().length < 2) return true;
        if (fragText.indexOf(']]') >= 0 || fragText.indexOf(':') >= 0) return true;
        if (fragText.charAt(0) === '<') return true;
        return false;
    }

    function escapeTagParens(name) {
        return String(name || '').replace(/\\?([()])/g, '\\$1');
    }

    function insertAtFragment(text, fragStart, caret, tagName) {
        const insert = escapeTagParens(tagName);
        return { text: text.slice(0, fragStart) + insert + text.slice(caret), caret: fragStart + insert.length };
    }

    function appendToPrompt(text, tagName) {
        const tag = escapeTagParens(tagName);
        const trimmedEnd = text.replace(/[ \t]+$/, '');
        if (trimmedEnd === '') return tag;
        if (/[,|\n]$/.test(trimmedEnd) || /\[\[$/.test(trimmedEnd)) return trimmedEnd + (/\n$/.test(trimmedEnd) ? '' : ' ') + tag;
        return trimmedEnd + ', ' + tag;
    }

    function formatCount(n) {
        n = Number(n) || 0;
        if (n >= 1e6) return (n / 1e6).toFixed(1).replace(/\.0$/, '') + 'M';
        if (n >= 1e3) return (n / 1e3).toFixed(1).replace(/\.0$/, '') + 'k';
        return String(n);
    }

    function escapeHtml(value) {
        return String(value == null ? '' : value)
            .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    }

    if (typeof module !== 'undefined' && module.exports) {
        module.exports = { extractFragment, fragmentRejected, escapeTagParens, insertAtFragment, appendToPrompt, formatCount };
    }
    if (typeof window === 'undefined' || typeof document === 'undefined') return;

    // ------------------------------------------------------------------
    // Shared status (active checkpoint + index readiness)
    // ------------------------------------------------------------------

    const API = '/api/tags';
    const PROMPT_SELECTORS = [
        '#positive_prompt textarea', '#negative_prompt textarea',
        '#inpaint_additional_prompt textarea', '#outpaint_additional_prompt textarea',
    ];
    const status = { model: { supported: false, sub_architecture: null, base_model: '' }, index: { state: 'not_installed', ready: false } };
    let lastModelName = null;
    let statusInFlight = null;
    let statusRevision = 0;

    function currentBaseModel() {
        const root = document.querySelector('#model_base_dropdown');
        if (!root) return '';
        const input = root.querySelector('input, select');
        return input ? String(input.value || '').trim() : '';
    }

    async function refreshStatus(force) {
        const name = currentBaseModel();
        if (!force && name === lastModelName && statusInFlight) return statusInFlight;
        lastModelName = name;
        const revision = ++statusRevision;
        status.model = { ...status.model, supported: false };
        closePopup();
        statusInFlight = (async () => {
            try {
                const url = API + '/status' + (name ? '?base_model=' + encodeURIComponent(name) : '');
                const response = await fetch(url);
                if (!response.ok) throw new Error('status ' + response.status);
                const payload = await response.json();
                if (revision !== statusRevision) return;
                status.model = payload.model || status.model;
                status.index = payload.index || status.index;
            } catch (error) {
                // Unresolved checkpoints stay unsupported until a successful lookup.
            }
            if (revision !== statusRevision) return;
            document.dispatchEvent(new CustomEvent('nex-tag-help-status', { detail: status }));
        })();
        return statusInFlight;
    }

    function watchModel() {
        const poll = () => {
            if (currentBaseModel() !== lastModelName) refreshStatus(true);
        };
        document.addEventListener('change', (event) => {
            if (event.target && event.target.closest && event.target.closest('#model_base_dropdown')) window.setTimeout(poll, 50);
        }, true);
        window.setInterval(poll, 1500);
        refreshStatus(true);
    }

    function findPrompt(selector) {
        return document.querySelector(selector);
    }

    function setTextareaValue(textarea, value, caret) {
        textarea.value = value;
        if (typeof caret === 'number') textarea.setSelectionRange(caret, caret);
        textarea.dispatchEvent(new Event('input', { bubbles: true }));
        textarea.dispatchEvent(new Event('change', { bubbles: true }));
    }

    // ------------------------------------------------------------------
    // Part 1: non-intrusive autocomplete
    // ------------------------------------------------------------------

    const ac = { popup: null, items: [], highlight: -1, textarea: null, frag: null, timer: null, abort: null };

    function ensurePopup() {
        if (ac.popup) return ac.popup;
        const popup = document.createElement('div');
        popup.className = 'nex-tag-ac-popup';
        popup.style.display = 'none';
        popup.addEventListener('mousedown', (event) => {
            event.preventDefault();
            const row = event.target.closest('[data-ac-index]');
            if (row) acceptItem(Number(row.dataset.acIndex));
        });
        document.body.appendChild(popup);
        ac.popup = popup;
        return popup;
    }

    function closePopup() {
        if (ac.timer) { window.clearTimeout(ac.timer); ac.timer = null; }
        if (ac.abort) { ac.abort.abort(); ac.abort = null; }
        ac.items = [];
        ac.highlight = -1;
        if (ac.popup) ac.popup.style.display = 'none';
    }

    function popupOpen() {
        return !!(ac.popup && ac.popup.style.display !== 'none' && ac.items.length);
    }

    function renderPopup() {
        const popup = ensurePopup();
        if (!ac.items.length || !ac.textarea) { popup.style.display = 'none'; return; }
        popup.innerHTML = ac.items.map((item, index) => `
            <div class="nex-tag-ac-row${index === ac.highlight ? ' is-active' : ''}" data-ac-index="${index}">
                <span class="nex-tag-ac-name nex-tc-${item.category}">${escapeHtml(item.display_tag)}</span>
                ${item.matched_alias ? `<span class="nex-tag-ac-alias">← ${escapeHtml(item.matched_alias)}</span>` : ''}
                <span class="nex-tag-ac-count">${formatCount(item.post_count)}</span>
            </div>`).join('');
        popup.style.display = 'block';
        const rect = ac.textarea.getBoundingClientRect();
        popup.style.left = Math.max(4, rect.left) + 'px';
        popup.style.width = Math.min(Math.max(rect.width, 260), 460) + 'px';
        // Side depends only on available room (stable while the list shrinks/grows).
        const spaceBelow = window.innerHeight - rect.bottom - 8;
        const spaceAbove = rect.top - 8;
        if (spaceBelow < 260 && spaceAbove > spaceBelow) {
            popup.style.top = 'auto';
            popup.style.bottom = (window.innerHeight - rect.top + 4) + 'px';
            popup.style.maxHeight = Math.min(260, spaceAbove) + 'px';
        } else {
            popup.style.bottom = 'auto';
            popup.style.top = (rect.bottom + 4) + 'px';
            popup.style.maxHeight = Math.min(260, spaceBelow) + 'px';
        }
        const active = popup.querySelector('.is-active');
        if (active) active.scrollIntoView({ block: 'nearest' });
    }

    function acceptItem(index) {
        const item = ac.items[index];
        const textarea = ac.textarea;
        if (!item || !textarea || !ac.frag) return;
        const caret = textarea.selectionStart;
        const result = insertAtFragment(textarea.value, ac.frag.start, caret, item.display_tag);
        closePopup();
        setTextareaValue(textarea, result.text, result.caret);
        textarea.focus();
    }

    function scheduleSuggest(textarea) {
        closePopup();
        ac.timer = window.setTimeout(() => suggest(textarea), 80);
    }

    async function suggest(textarea) {
        ac.timer = null;
        if (!status.model.supported || !status.index.ready) { closePopup(); return; }
        if (textarea.selectionStart !== textarea.selectionEnd) { closePopup(); return; }
        const frag = extractFragment(textarea.value, textarea.selectionStart);
        if (fragmentRejected(frag.text)) { closePopup(); return; }
        if (ac.abort) ac.abort.abort();
        const controller = new AbortController();
        ac.abort = controller;
        try {
            const query = frag.text.replace(/\\/g, '').trim();
            const url = `${API}/autocomplete?q=${encodeURIComponent(query)}&base_model=${encodeURIComponent(status.model.base_model || '')}&limit=25`;
            const response = await fetch(url, { signal: controller.signal });
            if (!response.ok) throw new Error('autocomplete ' + response.status);
            const payload = await response.json();
            if (controller.signal.aborted) return;
            ac.textarea = textarea;
            ac.frag = frag;
            ac.items = payload.supported && payload.ready ? (payload.items || []) : [];
            ac.highlight = -1;
            renderPopup();
        } catch (error) {
            if (error && error.name === 'AbortError') return;
            closePopup();
        }
    }

    function onKeyDown(event) {
        if (!popupOpen() || ac.textarea !== event.target) return;
        const key = event.key;
        if (key === 'ArrowDown' || key === 'ArrowUp') {
            event.preventDefault();
            const n = ac.items.length;
            ac.highlight = key === 'ArrowDown' ? (ac.highlight + 1) % n : (ac.highlight <= 0 ? n - 1 : ac.highlight - 1);
            renderPopup();
        } else if (key === 'Tab' && !event.shiftKey) {
            event.preventDefault();
            acceptItem(ac.highlight >= 0 ? ac.highlight : 0);
        } else if (key === 'Enter') {
            if (ac.highlight >= 0) {
                event.preventDefault();
                event.stopPropagation();
                acceptItem(ac.highlight);
            } else {
                closePopup();
            }
        } else if (key === 'Escape') {
            event.preventDefault();
            closePopup();
        }
    }

    const PROMPT_BOX_SELECTOR = '#positive_prompt, #negative_prompt, #inpaint_additional_prompt, #outpaint_additional_prompt';

    function isPromptTextarea(node) {
        return !!(node && node.tagName === 'TEXTAREA' && node.closest && node.closest(PROMPT_BOX_SELECTOR));
    }

    // Delegated listeners: independent of when/how Gradio renders the textareas.
    function bindAllTextareas() {
        if (document.documentElement.dataset.nexTagAcReady) return;
        document.documentElement.dataset.nexTagAcReady = '1';
        document.addEventListener('keydown', (event) => {
            if (isPromptTextarea(event.target)) onKeyDown(event);
        }, true);
        document.addEventListener('input', (event) => {
            if (event.isTrusted === false || !isPromptTextarea(event.target)) return;
            scheduleSuggest(event.target);
        }, true);
        document.addEventListener('focusout', (event) => {
            if (isPromptTextarea(event.target)) window.setTimeout(closePopup, 120);
        }, true);
        document.addEventListener('click', (event) => {
            if (isPromptTextarea(event.target)) closePopup();
        }, true);
        document.addEventListener('keyup', (event) => {
            if (isPromptTextarea(event.target) && ['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) closePopup();
        }, true);
    }

    // ------------------------------------------------------------------
    // Part 2: <nex-danbooru-tags> workspace tab
    // ------------------------------------------------------------------

    const CATEGORY_LABEL = { 0: 'general', 1: 'artist', 3: 'copyright', 4: 'character', 5: 'meta' };

    async function getJson(path) {
        const response = await fetch(API + path);
        if (!response.ok) {
            const error = new Error('HTTP ' + response.status);
            error.status = response.status;
            throw error;
        }
        return response.json();
    }

    class NexDanbooruTags extends HTMLElement {
        constructor() {
            super();
            this.state = {
                view: 'related', query: '', related: null, loading: false, error: '',
                groups: null, groupFilter: '', group: null, detail: null, notice: '', anchor: '',
            };
            this.pollTimer = null;
            this.onStatus = () => this.render();
        }

        connectedCallback() {
            if (this.dataset.ready) return;
            this.dataset.ready = '1';
            this.addEventListener('click', (event) => this.handleClick(event));
            this.addEventListener('keydown', (event) => {
                if (event.key === 'Enter' && event.target.matches('[data-role="query"]')) { event.preventDefault(); this.runSearch(event.target.value); }
            });
            this.addEventListener('input', (event) => {
                if (event.target.matches('[data-role="group-filter"]')) {
                    this.state.groupFilter = event.target.value;
                    window.clearTimeout(this.filterTimer);
                    this.filterTimer = window.setTimeout(() => this.loadGroups(), 150);
                }
            });
            document.addEventListener('nex-tag-help-status', this.onStatus);
            this.render();
            refreshStatus(true);
        }

        disconnectedCallback() {
            document.removeEventListener('nex-tag-help-status', this.onStatus);
            window.clearInterval(this.pollTimer);
        }

        // ---- actions

        async startDownload() {
            try {
                const response = await fetch(API + '/download', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
                const payload = await response.json();
                status.index = payload.index || status.index;
            } catch (error) {
                this.state.error = 'Could not start download: ' + error.message;
            }
            this.render();
            this.pollProgress();
        }

        pollProgress() {
            window.clearInterval(this.pollTimer);
            this.pollTimer = window.setInterval(async () => {
                await refreshStatus(true);
                const state = status.index.state;
                if (state !== 'downloading' && state !== 'building') {
                    window.clearInterval(this.pollTimer);
                    if (status.index.ready) { this.loadGroups(); }
                }
            }, 1200);
        }

        async runSearch(query, anchor) {
            query = String(query || '').trim();
            this.state.query = query;
            this.state.anchor = anchor || '';
            this.state.view = 'related';
            if (!query) { this.state.related = null; this.render(); return; }
            this.state.loading = true;
            this.state.error = '';
            this.render();
            try {
                let path = `/related?q=${encodeURIComponent(query)}&limit=30`;
                if (anchor) path += `&anchor=${encodeURIComponent(anchor)}`;
                this.state.related = await getJson(path);
            } catch (error) {
                this.state.error = 'Search failed: ' + error.message;
            }
            this.state.loading = false;
            this.render();
        }

        async openDetail(tag) {
            try {
                const payload = await getJson('/detail?tag=' + encodeURIComponent(tag));
                this.state.detail = payload.detail;
            } catch (error) {
                this.state.detail = null;
                this.state.error = error.status === 404 ? `No Danbooru tag found for "${tag}".` : 'Detail failed: ' + error.message;
            }
            this.render();
            const drawer = this.querySelector('.ndt-detail');
            if (drawer) drawer.scrollIntoView({ block: 'nearest' });
        }

        async loadGroups() {
            try {
                const payload = await getJson('/groups?q=' + encodeURIComponent(this.state.groupFilter || ''));
                this.state.groups = payload.groups || [];
            } catch (error) {
                this.state.groups = [];
            }
            this.render(true);
        }

        async openGroup(title) {
            this.state.view = 'groups';
            try {
                if (!this.state.groups) await this.loadGroups();
                this.state.group = (await getJson('/group?title=' + encodeURIComponent(title))).group;
            } catch (error) {
                this.state.group = null;
                this.state.error = 'Could not open tag group.';
            }
            this.render();
        }

        addToPrompt(tag, negative) {
            const textarea = findPrompt(negative ? '#negative_prompt textarea' : '#positive_prompt textarea');
            if (!textarea) { this.flash('Prompt box not found'); return; }
            setTextareaValue(textarea, appendToPrompt(textarea.value, tag.replace(/_/g, ' ')));
            this.flash(`Added "${tag.replace(/_/g, ' ')}" to the ${negative ? 'negative' : 'positive'} prompt`);
        }

        flash(message) {
            this.state.notice = message;
            const el = this.querySelector('.ndt-notice');
            if (el) { el.textContent = message; el.classList.add('is-visible'); }
            window.clearTimeout(this.noticeTimer);
            this.noticeTimer = window.setTimeout(() => {
                this.state.notice = '';
                const node = this.querySelector('.ndt-notice');
                if (node) { node.textContent = ''; node.classList.remove('is-visible'); }
            }, 2200);
        }

        handleClick(event) {
            const el = event.target.closest('[data-action]');
            if (!el) return;
            const action = el.dataset.action;
            const tag = el.dataset.tag || '';
            if (action === 'download') this.startDownload();
            else if (action === 'search') this.runSearch(this.querySelector('[data-role="query"]').value);
            else if (action === 'view') {
                this.state.view = el.dataset.view;
                if (this.state.view === 'groups' && !this.state.groups) this.loadGroups();
                this.render();
            }
            else if (action === 'detail') this.openDetail(tag);
            else if (action === 'pos') this.addToPrompt(tag, false);
            else if (action === 'neg') this.addToPrompt(tag, true);
            else if (action === 'anchor') this.runSearch(this.state.query, el.dataset.anchor || '');
            else if (action === 'group') this.openGroup(el.dataset.group);
            else if (action === 'close-detail') { this.state.detail = null; this.render(); }
            else if (action === 'quick-group') this.openGroup(el.dataset.group);
        }

        // ---- rendering

        pill(item, opts) {
            opts = opts || {};
            const alias = item.matched_alias ? `<span class="ndt-alias">← ${escapeHtml(item.matched_alias)}</span>` : '';
            const extra = opts.extra || '';
            return `
            <div class="ndt-row">
                <button type="button" class="ndt-tag nex-tc-${item.category}" data-action="detail" data-tag="${escapeHtml(item.tag)}" title="${escapeHtml(item.category_name)}">${escapeHtml(item.display_tag)}</button>
                ${alias}${extra}
                <span class="ndt-count">${formatCount(item.post_count)}</span>
                <span class="ndt-add">
                    <button type="button" class="ndt-mini" data-action="pos" data-tag="${escapeHtml(item.tag)}">+Pos</button>
                    <button type="button" class="ndt-mini ndt-neg" data-action="neg" data-tag="${escapeHtml(item.tag)}">+Neg</button>
                </span>
            </div>`;
        }

        renderHeader() {
            const m = status.model || {};
            const idx = status.index || {};
            const family = m.sub_architecture ? String(m.sub_architecture).replace(/^./, (c) => c.toUpperCase()) : (m.architecture || 'Unknown');
            const badge = m.supported
                ? `<span class="ndt-badge is-on">${escapeHtml(family)} — Autocomplete ON</span>`
                : `<span class="ndt-badge is-off">${escapeHtml(family || 'SDXL Base')} — Autocomplete OFF (non-Danbooru checkpoint)</span>`;
            let indexHtml;
            if (idx.ready) {
                const s = idx.stats || {};
                indexHtml = `<span class="ndt-index">Index ready · ${formatCount(s.tags || 0)} tags · ${formatCount(s.wikis || 0)} wikis · ${escapeHtml(idx.db_size_mb)} MB</span>`;
            } else if (idx.state === 'downloading' || idx.state === 'building') {
                const pct = Math.round((idx.progress || 0) * 100);
                indexHtml = `<div class="ndt-progress"><div class="ndt-progress-bar" style="width:${pct}%"></div></div><span class="ndt-index">${escapeHtml(idx.message || '')} (${pct}%)</span>`;
            } else {
                const sources = (idx.sources || []).map((s) => `${escapeHtml(s.repo)} [${escapeHtml(s.license)}]`).join(' + ');
                indexHtml = `
                    <div class="ndt-setup">
                        <button type="button" class="ndt-primary" data-action="download">Download &amp; Build Tag Index</button>
                        <span class="ndt-index">${idx.state === 'error' ? 'Failed: ' + escapeHtml(idx.error || '') : 'One-time setup, about ' + escapeHtml(idx.download_mb || 286) + ' MB download.'}</span>
                        <p class="ndt-source-note">Downloaded directly from Hugging Face (${sources}) and stored locally outside Git. Danbooru wiki text belongs to its community; it is used here only on your machine.</p>
                    </div>`;
            }
            return `<div class="ndt-header">${badge}${indexHtml}<span class="ndt-notice${this.state.notice ? ' is-visible' : ''}">${escapeHtml(this.state.notice)}</span></div>`;
        }

        renderRelated() {
            const r = this.state.related;
            const search = `
                <div class="ndt-search">
                    <input type="text" data-role="query" value="${escapeHtml(this.state.query)}" placeholder="Search concept or tag (e.g. wide angle, clasped hands behind head)...">
                    <button type="button" class="ndt-primary" data-action="search">Search</button>
                </div>`;
            if (this.state.loading) return search + '<p class="ndt-empty">Searching…</p>';
            if (!r) return search + '<p class="ndt-empty">Describe a pose, view or concept to find the Danbooru tags that express it.</p>';
            if (r.ready === false) return search + '<p class="ndt-empty">Download the tag index first.</p>';
            const anchors = (r.anchors || []).map((a) => `<button type="button" class="ndt-chip${this.state.anchor === a.tag ? ' is-active' : ''}" data-action="anchor" data-anchor="${escapeHtml(a.tag)}">${escapeHtml(a.display_tag)}</button>`).join('');
            const tagRows = (r.tag_matches || []).map((m) => this.pill(m)).join('') || '<p class="ndt-empty">No tag matches.</p>';
            const coocRows = (r.cooccurrence || []).map((m) => this.pill(m, { extra: `<span class="ndt-cos" title="cosine similarity · via ${escapeHtml(m.from_anchor_display)}">${m.cosine.toFixed(3)}</span>` })).join('') || '<p class="ndt-empty">No co-occurrence data for these tags.</p>';
            const wikiRows = (r.wiki_matches || []).map((m) => `
                <div class="ndt-wiki-item">${this.pill(m)}<p class="ndt-snippet">${escapeHtml(m.snippet)}</p></div>`).join('') || '<p class="ndt-empty">No wiki matches.</p>';
            const groups = (r.matching_groups || []).map((g) => `<button type="button" class="ndt-chip" data-action="group" data-group="${escapeHtml(g.title)}">${escapeHtml(g.display_name)} <small>${g.tag_count}</small></button>`).join('') || '<p class="ndt-empty">No matching tag groups.</p>';
            return `${search}
                <div class="ndt-columns">
                    <section class="ndt-card"><h4>Tag &amp; Alias Matches</h4>${tagRows}</section>
                    <section class="ndt-card"><h4>Frequently Co-occurring Tags</h4>
                        <div class="ndt-anchors">${anchors ? 'From: ' + anchors : ''}</div>${coocRows}</section>
                    <section class="ndt-card"><h4>Wiki Text Matches</h4>${wikiRows}</section>
                    <section class="ndt-card"><h4>Matching Tag Groups</h4><div class="ndt-chips">${groups}</div></section>
                </div>`;
        }

        renderGroups() {
            const quick = ['Image composition', 'Posture', 'Hands', 'Gestures', 'Lighting', 'Focus tags', 'Attire'].map((label) =>
                `<button type="button" class="ndt-chip" data-action="quick-group" data-group="tag_group:${label.toLowerCase().replace(/ /g, '_')}">${label}</button>`).join('');
            const list = (this.state.groups || []).map((g) => `
                <button type="button" class="ndt-group-item${this.state.group && this.state.group.title === g.title ? ' is-active' : ''}" data-action="group" data-group="${escapeHtml(g.title)}">
                    <span>${escapeHtml(g.display_name)}</span><small>${g.tag_count}</small></button>`).join('') || '<p class="ndt-empty">No groups.</p>';
            const g = this.state.group;
            let body = '<p class="ndt-empty">Choose a tag group to browse its sections.</p>';
            if (g) {
                const sections = g.sections.map((s) => `
                    <div class="ndt-section">
                        <h5>${escapeHtml(s.title)}</h5>
                        ${s.items.map((item) => `<div class="ndt-indent-${Math.min(item.depth || 1, 3)}">${this.pill(item)}${item.note ? `<span class="ndt-note">${escapeHtml(item.note)}</span>` : ''}</div>`).join('')}
                    </div>`).join('');
                body = `<div class="ndt-group-head"><h3>${escapeHtml(g.display_name)}</h3>
                    <a href="${escapeHtml(g.danbooru_url)}" target="_blank" rel="noopener noreferrer">Open on Danbooru ↗</a></div>${sections}`;
            }
            return `<div class="ndt-groups">
                <aside class="ndt-group-list">
                    <input type="text" data-role="group-filter" value="${escapeHtml(this.state.groupFilter)}" placeholder="Filter tag groups...">
                    <div class="ndt-chips">${quick}</div>
                    <div class="ndt-group-scroll">${list}</div>
                </aside>
                <div class="ndt-group-body">${body}</div></div>`;
        }

        renderWiki(detail) {
            const known = new Set((detail.wiki_links || []).map((t) => t.tag));
            let text = String(detail.wiki_body || '')
                .replace(/\[tn\][\s\S]*?\[\/tn\]/gi, '')
                .replace(/\[\/?(?:expand|b|i|u|s|quote|code|spoiler|nodtext|table|thead|tbody|tr|th|td|section|color)(?:=[^\]]*)?\]/gi, '');
            const lines = text.split(/\r?\n/).map((line) => {
                let html = escapeHtml(line).replace(/\[\[([^\]\n]+?)\]\]/g, (match, inner) => {
                    const parts = inner.split('|');
                    const key = parts[0].split('#')[0].trim().toLowerCase().replace(/\s+/g, '_');
                    const label = (parts[1] || parts[0]).trim();
                    return known.has(key) ? `<a href="#" class="ndt-wlink" data-action="detail" data-tag="${key}">${label}</a>` : `<span class="ndt-wplain">${label}</span>`;
                });
                const h = html.match(/^h([1-6])(?:#[^\s.]+)?\.\s*(.*)$/);
                if (h) return `<h5>${h[2]}</h5>`;
                if (/^\*+\s/.test(html)) return `<div class="ndt-bullet">${html.replace(/^\*+\s*/, '')}</div>`;
                return html.trim() ? `<p>${html}</p>` : '';
            });
            return lines.join('');
        }

        renderDetail() {
            const d = this.state.detail;
            if (!d) return '';
            const chips = (list) => list.map((t) => `<button type="button" class="ndt-chip nex-tc-${t.category}" data-action="detail" data-tag="${escapeHtml(t.tag)}">${escapeHtml(t.display_tag)}</button>`).join('');
            const sect = (title, html) => html ? `<h5>${title}</h5><div class="ndt-chips">${html}</div>` : '';
            return `
            <aside class="ndt-detail">
                <div class="ndt-detail-head">
                    <h3 class="nex-tc-${d.category}">${escapeHtml(d.display_tag)}</h3>
                    <button type="button" class="ndt-mini" data-action="close-detail">Close</button>
                </div>
                <div class="ndt-meta">${escapeHtml(d.category_name)} · ${formatCount(d.post_count)} posts
                    <span class="ndt-add"><button type="button" class="ndt-mini" data-action="pos" data-tag="${escapeHtml(d.tag)}">+Pos</button>
                    <button type="button" class="ndt-mini ndt-neg" data-action="neg" data-tag="${escapeHtml(d.tag)}">+Neg</button></span></div>
                <a class="ndt-wiki-link" href="${escapeHtml(d.danbooru_url)}" target="_blank" rel="noopener noreferrer">Open Danbooru Wiki Page ↗</a>
                ${d.aliases && d.aliases.length ? `<h5>Aliases</h5><p class="ndt-alias-list">${d.aliases.map(escapeHtml).join(', ')}</p>` : ''}
                <h5>Wiki</h5><div class="ndt-wiki">${d.wiki_body ? this.renderWiki(d) : '<p class="ndt-empty">No wiki page.</p>'}</div>
                ${sect('See also', chips(d.see_also || []))}
                ${sect('Implies', chips(d.implies || []))}
                ${sect('Implied by', chips(d.implied_by || []))}
                ${sect('Often appears with', chips(d.cooccurrence || []))}
                ${d.tag_groups && d.tag_groups.length ? `<h5>Tag groups</h5><div class="ndt-chips">${d.tag_groups.map((g) => `<button type="button" class="ndt-chip" data-action="group" data-group="${escapeHtml(g.title)}">${escapeHtml(g.display_name)} <small>${escapeHtml(g.section)}</small></button>`).join('')}</div>` : ''}
            </aside>`;
        }

        render(keepFocus) {
            const filterFocused = keepFocus && document.activeElement && document.activeElement.matches && document.activeElement.matches('[data-role="group-filter"]');
            const idx = status.index || {};
            const body = idx.ready
                ? (this.state.view === 'groups' ? this.renderGroups() : this.renderRelated())
                : '<p class="ndt-empty">Build the local tag index to search related tags, browse tag groups and read wiki entries.</p>';
            this.innerHTML = `
                <div class="ndt-shell${this.state.detail ? ' has-detail' : ''}">
                    ${this.renderHeader()}
                    ${this.state.error ? `<p class="ndt-error">${escapeHtml(this.state.error)}</p>` : ''}
                    <div class="ndt-main">
                        <div class="ndt-tabs">
                            <button type="button" class="${this.state.view === 'related' ? 'is-active' : ''}" data-action="view" data-view="related">Related Tags</button>
                            <button type="button" class="${this.state.view === 'groups' ? 'is-active' : ''}" data-action="view" data-view="groups">Tag Groups</button>
                        </div>
                        <div class="ndt-content">${body}</div>
                    </div>
                    ${this.renderDetail()}
                </div>`;
            if (filterFocused) {
                const input = this.querySelector('[data-role="group-filter"]');
                if (input) { input.focus(); input.setSelectionRange(input.value.length, input.value.length); }
            }
        }
    }

    if (!customElements.get('nex-danbooru-tags')) {
        customElements.define('nex-danbooru-tags', NexDanbooruTags);
    }

    // ------------------------------------------------------------------
    // Startup
    // ------------------------------------------------------------------

    function start() {
        window.nexTagHelp = { status, ac, currentBaseModel };
        watchModel();
        bindAllTextareas();
        document.addEventListener('mousedown', (event) => {
            if (ac.popup && !ac.popup.contains(event.target) && event.target !== ac.textarea) closePopup();
        });
    }

    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
