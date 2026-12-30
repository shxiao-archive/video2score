"use strict";

// Web UI for video2score: new conversion (URL or dropped video/PDF), active tasks, score library (search, re-recognize, retry, clear video cache),
// job details (recognition summary, edit title/artist, measures to review), Bilibili QR login, and update check.
const TOKEN = document.querySelector('meta[name="token"]').content;
const $ = (selector) => document.querySelector(selector);

// ---------------------------------------------------------------- Utilities

async function api(path, options = {}) {
  const init = { method: options.method || "GET", headers: { "X-Token": TOKEN } };
  if (options.json !== undefined) {
    init.method = options.method || "POST";
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(options.json);
  }
  const response = await fetch("/api/" + path, init);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `出错了（${response.status}）`);
  return data;
}

function fileUrl(job, path, key, download) {
  const query = new URLSearchParams({ t: TOKEN, path });
  if (key) query.set("key", key);
  if (download) query.set("download", "1");
  return `/api/jobs/${job}/file?${query}`;
}

// Create a DOM element: h("div", {class: "x", onclick: fn}, children or text...)
function h(tag, attrs = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
    else if (name === "class") element.className = value;
    else element.setAttribute(name, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === undefined || child === null || child === false) continue;
    element.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return element;
}

let toastTimer = null;
function toast(text) {
  const box = $("#toast");
  box.textContent = text;
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (box.hidden = true), 3500);
}

async function guarded(action) {
  try {
    return await action();
  } catch (error) {
    toast(error.message);
  }
}

// ---------------------------------------------------------------- State & Tasks

let state = { tasks: [] };
let lastActive = new Set();

async function refreshState() {
  try {
    state = await api("state");
  } catch {
    // During an update the old process exits and the new version opens a fresh page once installed. If download fails or is cancelled, the backend resets `updating`, so this branch is not reached.
    if (state.updating) document.body.replaceChildren(h("main", {}, h("section", { class: "card" }, h("h2", {}, "正在安装新版本"), h("p", { class: "muted" }, "装好后会自动打开新的页面，可以关闭这个页面了。"))));
    return;
  }
  renderNotices();
  renderLogin();
  renderTasks();
  const active = new Set(state.tasks.filter((task) => task.state === "queued" || task.state === "running").map((task) => task.id));
  // A task just finished: refresh the score list.
  if ([...lastActive].some((id) => !active.has(id))) refreshJobs();
  lastActive = active;
}

function renderNotices() {
  const box = $("#notices");
  box.replaceChildren();
  if (state.translocated) {
    box.append(h("div", { class: "notice" },
      "macOS 把程序放在了临时的只读位置运行，转出的谱没法存进 video2score/data。请退出后把整个 video2score 文件夹挪到别的位置（比如\"应用程序\"或\"文稿\"）再打开；或者在终端运行：",
      h("br"), h("code", {}, `xattr -dr com.apple.quarantine "${state.app_root}"`)));
  }
  if (!state.browser) {
    box.append(h("div", { class: "notice" }, "没找到打印用的浏览器：排版 PDF 暂时不能导出（打包好的程序自带，从仓库运行时请用 python packaging/build.py --browser 下载，或安装 Chrome）。其他功能不受影响。"));
  }
  if (!state.node) {
    box.append(h("div", { class: "notice" }, "没找到 Node.js：排版 PDF 暂时不能导出。"));
  }
  if (state.update && !state.updating) {
    box.append(h("div", { class: "notice" },
      `有新版本 v${state.update.version}（现在是 v${state.version}）。`,
      state.update.page ? h("a", { href: state.update.page, target: "_blank", rel: "noopener" }, "看更新说明") : null, " ",
      state.can_update ? h("button", { class: "small", onclick: installUpdate }, "更新并重启") : "从源码运行的请拉取新代码。"));
  }
  const pdf = document.querySelector('input[name="export"][value="pdf"]');
  pdf.disabled = !state.browser || !state.node;
  if (pdf.disabled) pdf.checked = false;
  $("#data-dir").textContent = state.data_dir ? `文件都在 ${state.data_dir}` : "";
}

function renderLogin() {
  $("#login-button").textContent = state.logged_in ? "B 站已登录 · 退出登录" : "B 站登录";
}

const STATES = { queued: "排队中", running: "进行中", done: "完成", failed: "失败", cancelled: "已取消" };
const KINDS = { export: "导出：", reread: "重新识别：", relayout: "重排 PDF：" };

function renderTasks() {
  const list = $("#tasks");
  const tasks = state.tasks.filter((task) => task.state === "queued" || task.state === "running" || task.state === "failed" || task.error);
  $("#tasks-card").hidden = tasks.length === 0;
  list.replaceChildren(...tasks.map((task) => {
    const live = task.state === "queued" || task.state === "running";
    return h("li", { class: "task" },
      h("div", { class: "row space" },
        h("strong", {}, (KINDS[task.kind] || "") + task.label),
        live ? h("button", { class: "small", onclick: () => guarded(async () => { await api(`tasks/${task.id}/cancel`, { json: {} }); refreshState(); }) }, "取消") : null),
      live ? h("div", { class: "progress" }, h("div", { style: `width:${Math.round(task.progress * 100)}%` })) : null,
      h("div", { class: "small muted" }, task.state === "running" ? taskStatusText(task) : STATES[task.state]),
      task.error ? h("div", { class: "error" }, task.error) : null);
  }));
}

function taskStatusText(task) {
  const percent = `${Math.round(task.progress * 100)}%`;
  const eta = task.eta_seconds !== null && task.eta_seconds !== undefined
    ? `，约剩${formatDuration(task.eta_seconds)}` : "";
  const phase = task.phase_seconds !== null && task.phase_seconds !== undefined
    ? `，本阶段${formatDuration(task.phase_seconds)}` : "";
  return `${task.stage}（${percent}${eta}${phase}）`;
}

function formatDuration(seconds) {
  seconds = Math.max(0, Math.round(seconds));
  if (seconds < 60) return `${seconds}秒`;
  const minutes = Math.floor(seconds / 60);
  const rest = seconds % 60;
  return rest ? `${minutes}分${rest}秒` : `${minutes}分钟`;
}

// ---------------------------------------------------------------- Score Library

let allJobs = [];

async function refreshJobs() {
  const jobs = await guarded(() => api("jobs"));
  if (!jobs) return;
  allJobs = jobs;
  renderJobs();
}

function renderJobs() {
  // Hide search and filter controls (and ignore their values) when there are few jobs.
  const many = allJobs.length >= 6;
  $("#job-filter").hidden = !many;
  const words = many ? $("#job-search").value.trim().toLowerCase() : "";
  const pending = many && $("#job-pending").checked;
  const shown = allJobs.filter((job) => (!pending || job.issues > 0)
    && (!words || [job.title, job.artist, job.credit].join(" ").toLowerCase().includes(words)));
  $("#jobs-empty").hidden = shown.length > 0;
  $("#jobs-empty").textContent = allJobs.length ? "没有对得上的谱。" : "还没有转过谱。";
  $("#jobs").replaceChildren(...shown.map(renderJob));
  const cache = allJobs.reduce((sum, job) => sum + (job.cache || 0), 0);
  $("#clear-cache").hidden = cache === 0;
  $("#clear-cache").textContent = `清理视频缓存（${Math.max(1, Math.round(cache / 1048576))} MB）`;
}

function checkedExports() {
  return [...document.querySelectorAll('input[name="export"]:checked')].map((box) => box.value);
}

function renderJob(job) {
  const tags = [];
  if (job.status === "failed") tags.push(h("span", { class: "tag bad" }, "失败"));
  else if (job.status === "running") tags.push(h("span", { class: "tag bad" }, "没跑完"));
  else if (job.status === "captured") tags.push(h("span", { class: "tag" }, "只有截图谱"));
  if (job.issues) tags.push(h("span", { class: "tag warn" }, `${job.issues} 处要核对`));
  const exportSelect = h("select", { "aria-label": "补导出的格式" },
    h("option", { value: "pdf" }, "排版 PDF"), h("option", { value: "gp" }, "GP（.gp）"),
    h("option", { value: "gpx" }, "GP6（.gpx）"), h("option", { value: "gp5" }, "GP5（.gp5）"));
  return h("li", { class: "job" },
    h("div", { class: "job-title", onclick: () => openDetail(job.id) }, job.title, ...tags),
    h("div", { class: "job-meta" }, [job.artist, job.created, job.measures ? `${job.measures} 小节` : null].filter(Boolean).join(" · ")),
    job.error ? h("div", { class: "error" }, job.error) : null,
    h("div", { class: "files" }, job.files.map((file) => h("a", {
      href: fileUrl(job.id, file.path, file.key, !file.path.endsWith(".pdf")),
      target: file.path.endsWith(".pdf") ? "_blank" : null,
      title: file.path.endsWith(".pdf") ? "在浏览器里打开" : "下载",
    }, file.label))),
    h("div", { class: "actions" },
      h("button", { class: "small", onclick: () => openDetail(job.id) }, job.issues ? "看要核对的小节" : "详情"),
      job.can_export ? [exportSelect, h("button", {
        class: "small",
        onclick: () => guarded(async () => { await api(`jobs/${job.id}/export`, { json: { exports: [exportSelect.value] } }); toast("已加入队列"); refreshState(); }),
      }, "补导出")] : null,
      job.reread === null ? h("button", { class: "small", onclick: () => reread(job) }, "重新识别") : null,
      job.can_retry ? h("button", {
        class: "small",
        title: "按原来的链接或视频文件重新转，导出格式按上面勾的",
        onclick: () => guarded(async () => { await api(`jobs/${job.id}/retry`, { json: { exports: checkedExports() } }); toast("已重新开始，进度在上面"); refreshState(); }),
      }, "重试") : null,
      h("button", { class: "small", onclick: () => guarded(() => api(`jobs/${job.id}/open`, { json: {} })) }, "打开文件夹"),
      h("button", {
        class: "small danger",
        onclick: () => guarded(async () => {
          if (!confirm(`删除"${job.title}"？会移到 data/trash 里，需要时可以拿回来。`)) return;
          await api(`jobs/${job.id}/remove`, { json: {} });
          toast("已移到回收站");
          refreshJobs();
        }),
      }, "删除")));
}

async function reread(job) {
  if (!confirm(`用存下的小节图重新识别"${job.title}"？MusicXML 会重写，已有的导出跟着重导（旧的 Guitar Pro 文件改名留着）。`)) return;
  await guarded(async () => { await api(`jobs/${job.id}/reread`, { json: {} }); toast("已加入队列"); refreshState(); });
}

async function clearCache() {
  if (!confirm("把转完的谱里下载的视频移到回收站？谱和小节图都不受影响，重新识别也用不着视频。清空回收站后才真正腾出空间。")) return;
  const data = await guarded(() => api("cache/clear", { json: {} }));
  if (data) {
    toast(`已把 ${(data.moved / 1048576).toFixed(1)} MB 视频移到回收站`);
    refreshJobs();
  }
}

async function emptyTrash() {
  if (!confirm("清空回收站？里面的谱和视频会真的删掉，不能恢复。")) return;
  const data = await guarded(() => api("trash/empty", { json: {} }));
  if (data) toast(`回收站已清空，腾出了 ${(data.freed / 1048576).toFixed(1)} MB`);
}

async function openDetail(id) {
  const job = await guarded(() => api(`jobs/${id}`));
  if (!job) return;
  $("#detail-title").textContent = job.title;
  const body = $("#detail-body");
  const titleInput = h("input", { type: "text", value: job.title, maxlength: 200 });
  const artistInput = h("input", { type: "text", value: job.artist || "", maxlength: 200 });
  const done = job.status === "captured" || job.status === "omr_done";
  const severityRank = { error: 0, warn: 1, info: 2 };
  const check = job.issue_list
    .filter((item) => !item.minor)
    .sort((a, b) => (a.scope === "song" ? 0 : 1) - (b.scope === "song" ? 0 : 1) || (severityRank[a.severity] ?? 9) - (severityRank[b.severity] ?? 9));
  const minor = job.issue_list.filter((item) => item.minor);
  const checkBox = h("div", {});
  const checkTitle = h("h2", {});
  let filterMode = "all";

  function updateCheckList() {
    const unchecked = check.filter((item) => !item.checked).length;
    checkTitle.textContent = check.length
      ? `要核对的地方（未核对 ${unchecked} / 共 ${check.length}）`
      : "没有要核对的地方";
    const visible = check.filter((item) => {
      if (filterMode === "pending") return !item.checked;
      if (filterMode === "error") return item.severity === "error";
      return true;
    });
    checkBox.replaceChildren(
      ...(visible.length
        ? visible.map((item) => issueItem(job, item, updateCheckList))
        : [h("p", { class: "muted small" }, "当前筛选下没有条目。")]),
    );
  }

  const filterBar = check.length > 1 ? h("div", { class: "issue-filters" },
    ...[
      ["all", "全部"],
      ["pending", "未核对"],
      ["error", "仅严重"],
    ].map(([mode, label]) => {
      const btn = h("button", {
        class: "small" + (mode === "all" ? " active" : ""),
        onclick: () => {
          filterMode = mode;
          for (const sibling of filterBar.children) sibling.classList.remove("active");
          btn.classList.add("active");
          updateCheckList();
        },
      }, label);
      return btn;
    })) : null;

  updateCheckList();
  body.replaceChildren(h("div", {},
    h("p", { class: "muted small" }, [job.artist, job.created, job.status_text].filter(Boolean).join(" · ")),
    job.link ? h("p", { class: "small" }, "出处：", h("a", { href: job.link, target: "_blank", rel: "noreferrer" }, job.credit || job.link)) : null,
    job.error ? h("p", { class: "error" }, job.error) : null,
    job.info.length ? h("dl", { class: "info" }, job.info.map(([name, value]) => [h("dt", {}, name), h("dd", {}, value)])) : null,
    job.tempo_override && job.reread === null ? tempoForm(job.id, job.tempo_override) : null,
    h("div", { class: "rename" },
      h("label", {}, "曲名", titleInput),
      h("label", {}, "原唱", artistInput),
      h("button", { class: "small", onclick: () => rename(job, titleInput.value, artistInput.value) }, "保存")),
    done && job.reread ? h("p", { class: "muted small" }, "不能重新识别：" + job.reread) : null,
    checkTitle,
    filterBar,
    checkBox,
    minor.length ? h("details", { class: "minor-group" },
      h("summary", {}, `已自动修正，可略看（${minor.length}）`),
      ...minor.map((item) => issueItem(job, item, null))) : null));
  $("#detail").showModal();
}

function videoJumpUrl(link, seconds) {
  if (!link || typeof seconds !== "number") return null;
  const sec = Math.max(0, Math.floor(seconds));
  try {
    const url = new URL(link);
    if (url.hostname.includes("bilibili.com") || url.hostname.includes("b23.tv")) {
      url.searchParams.set("t", String(sec));
      return url.toString();
    }
    if (url.hostname.includes("youtube.com") || url.hostname.includes("youtu.be")) {
      url.searchParams.set("t", `${sec}s`);
      return url.toString();
    }
  } catch {}
  return null;
}

// One review item: measure number, video timestamp (clickable for online videos), reviewed checkbox, raw/cleaned image toggle, adjacent measure previews, and inline tempo fix.
function issueItem(job, item, onToggle) {
  const id = job.id;
  const image = item.image ? h("img", { src: fileUrl(id, item.image), alt: `第 ${item.number} 小节` }) : null;
  let raw = false;
  const toggle = image && item.raw ? h("button", { class: "small", onclick: () => {
    raw = !raw;
    image.src = fileUrl(id, raw ? item.raw : item.image);
    toggle.textContent = raw ? "看干净图" : "看原图";
  } }, "看原图") : null;

  const neighborStrip = h("div", { class: "neighbors", hidden: true });
  let neighborsLoaded = false;
  const hasNeighbors = Boolean(item.prev_image || item.next_image);
  const neighborBtn = image && hasNeighbors ? h("button", { class: "small", onclick: () => {
    neighborStrip.hidden = !neighborStrip.hidden;
    neighborBtn.textContent = neighborStrip.hidden ? "看前后小节" : "收起前后";
    if (!neighborsLoaded) {
      neighborsLoaded = true;
      const cards = [
        item.prev_image ? ["前一小节" + (item.prev_number ? `（#${item.prev_number}）` : ""), item.prev_image] : null,
        item.image ? ["当前" + (item.number ? `（#${item.number}）` : ""), item.image] : null,
        item.next_image ? ["后一小节" + (item.next_number ? `（#${item.next_number}）` : ""), item.next_image] : null,
      ].filter(Boolean);
      neighborStrip.replaceChildren(...cards.map(([caption, path]) => h("figure", {},
        h("figcaption", { class: "muted small" }, caption),
        h("img", { src: fileUrl(id, path), alt: caption }))));
    }
  } }, "看前后小节") : null;

  const seconds = typeof item.seconds === "number" ? Math.floor(item.seconds) : null;
  let timeEl = null;
  if (seconds !== null) {
    const clock = `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
    const label = job.layout === "page" ? `从 ${clock} 开始出现` : `视频 ${clock}`;
    const jump = videoJumpUrl(job.link, seconds);
    timeEl = jump
      ? h("a", { class: "small", href: jump, target: "_blank", rel: "noreferrer", title: "在新标签页跳到视频对应位置" }, label)
      : h("span", { class: "muted small" }, label);
  }

  const card = h("div", { class: "issue" + (item.checked ? " checked" : "") });
  const checkControl = !item.minor && item.review_key ? h("label", { class: "check small issue-check" },
    h("input", {
      type: "checkbox",
      checked: Boolean(item.checked),
      onchange: async (event) => {
        const next = event.target.checked;
        const res = await guarded(() => api(`jobs/${id}/review`, { json: { key: item.review_key, checked: next } }));
        if (!res) {
          event.target.checked = !next;
          return;
        }
        item.checked = res.checked;
        card.classList.toggle("checked", item.checked);
        if (onToggle) onToggle();
        const listed = allJobs.find((other) => other.id === id);  // Update only this job's count instead of refetching the full list (which takes >0.5s with hundreds of jobs)
        if (listed) listed.issues = res.remaining;
        renderJobs();
      },
    }),
    "已核对") : null;

  const hasTempoIssue = (item.items || []).some((entry) => entry.code === "tempo_estimated" || entry.code === "tempo_missing");
  const tempo = hasTempoIssue && job.reread === null ? tempoForm(id, ((item.issues[0] || "").match(/估成\s*(\d+)/) || [])[1]) : null;

  card.append(...[
    h("div", { class: "issue-head" },
      h("strong", {}, item.number ? `第 ${item.number} 小节` : "全曲"),
      item.severity === "error" && !item.minor ? h("span", { class: "tag bad" }, "严重") : null,
      timeEl,
      toggle,
      neighborBtn,
      checkControl),
    h("ul", {}, item.issues.map((text) => h("li", {}, text))),
    tempo,
    neighborStrip,
    image,
  ].filter(Boolean));  // append(null) would insert the literal string "null"
  return card;
}

function tempoForm(id, value) {
  const input = h("input", { type: "number", min: 20, max: 320, step: 1, value: value || "", placeholder: "BPM", class: "tempo-input" });
  return h("div", { class: "tempo-fix" },
    h("span", { class: "muted small" }, "手动修正速度："),
    input,
    h("button", {
      class: "small",
      onclick: () => guarded(async () => {
        const bpm = Number(input.value);
        if (!Number.isInteger(bpm) || bpm < 20 || bpm > 320) throw new Error("速度请填 20 到 320 之间的整数。");
        await api(`jobs/${id}/tempo`, { json: { tempo: bpm } });
        toast("已保存速度并加入重新识别队列");
        $("#detail").close();
        refreshState();
      }),
    }, "保存并重读"));
}

async function rename(job, title, artist) {
  const data = await guarded(() => api(`jobs/${job.id}/rename`, { json: { title, artist } }));
  if (!data) return;
  $("#detail-title").textContent = data.title;
  const gp = job.files.some((file) => file.key.startsWith("gp"));
  toast("已保存" + (gp ? "。Guitar Pro 文件要换成新名字，请再点一次补导出" : ""));
  refreshJobs();
  refreshState();
}

// ---------------------------------------------------------------- New Conversion

let chosenFile = null;

function chooseFile(file) {
  chosenFile = file || null;
  $("#drop").classList.toggle("chosen", Boolean(chosenFile));
  $("#drop-text").textContent = chosenFile ? `已选：${chosenFile.name}（点这里换一个）` : "或者把视频文件或打谱软件（Guitar Pro、MuseScore）导出的 PDF 拖到这里（也可以点这里选择）";
  $("#link-row").hidden = !chosenFile;
  if (chosenFile) $("#source").value = "";
}

function upload(file) {
  // Use XMLHttpRequest to track upload progress (video files can be large).
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", `/api/upload?name=${encodeURIComponent(file.name)}`);
    request.setRequestHeader("X-Token", TOKEN);
    request.upload.onprogress = (event) => {
      if (event.lengthComputable) $("#upload-status").textContent = `正在载入视频 ${Math.round((event.loaded / event.total) * 100)}%`;
    };
    request.onload = () => {
      // If the response is not JSON, JSON.parse would throw here and leave the Promise unsettled, keeping the Start button stuck disabled.
      let data = {};
      try { data = JSON.parse(request.responseText || "{}"); } catch {}
      if (request.status === 200) resolve(data);
      else reject(new Error(data.error || "上传失败"));
    };
    request.onerror = () => reject(new Error("上传失败"));
    request.send(file);
  });
}

async function startConvert(event) {
  event.preventDefault();
  const exports = checkedExports();
  const button = $("#start");
  button.disabled = true;
  try {
    let source = $("#source").value.trim();
    let label = source;
    if (chosenFile) {
      const saved = await upload(chosenFile);
      source = saved.path;
      label = chosenFile.name;
    }
    if (!source) throw new Error("请粘贴视频链接，或拖入一个视频文件或 PDF 谱。");
    await api("convert", { json: { source, label, exports, instrument: document.querySelector('input[name="instrument"]:checked').value, link: chosenFile ? $("#link").value.trim() : null } });
    $("#source").value = "";
    $("#link").value = "";
    chooseFile(null);
    toast("已开始，进度在下面");
    refreshState();
  } catch (error) {
    toast(error.message);
  } finally {
    button.disabled = false;
    $("#upload-status").textContent = "";
  }
}

// ---------------------------------------------------------------- Login & Quit

let loginKey = null;
let loginTimer = null;

async function openLogin() {
  if (state.logged_in) {
    if (!confirm("退出 B 站登录？")) return;
    await guarded(() => api("logout", { json: {} }));
    return refreshState();
  }
  $("#login-qr").removeAttribute("src");
  $("#login-status").textContent = "正在获取二维码……";
  $("#login").showModal();
  const data = await guarded(() => api("login", { json: {} }));
  if (!data) return $("#login").close();
  loginKey = data.key;
  $("#login-qr").src = data.qr;
  $("#login-status").textContent = "用哔哩哔哩手机客户端扫码";
  clearInterval(loginTimer);
  loginTimer = setInterval(pollLogin, 2000);
}

async function pollLogin() {
  if (!$("#login").open) return clearInterval(loginTimer);
  const data = await api(`login?key=${encodeURIComponent(loginKey)}`).catch((error) => ({ status: "error", error: error.message }));
  const text = { waiting: "用哔哩哔哩手机客户端扫码", scanned: "已扫码，请在手机上确认", expired: "二维码已失效，请关掉重新打开", error: data.error };
  if (data.status === "logged_in") {
    clearInterval(loginTimer);
    $("#login").close();
    toast("登录成功");
    return refreshState();
  }
  $("#login-status").textContent = text[data.status] || "";
  if (data.status === "expired") clearInterval(loginTimer);
}

async function installUpdate() {
  if (!confirm(`下载 v${state.update.version} 并重启视频转谱？转出的谱和登录信息都会保留。`)) return;
  await guarded(async () => {
    await api("update", { json: {} });
    refreshState();
  });
}

async function checkUpdate() {
  const data = await guarded(() => api("update/check", { json: {} }));
  if (!data) return;
  state.update = data.update;
  renderNotices();
  toast(data.update ? `有新版本 v${data.update.version}，见页面上方` : `已经是最新版本 v${state.version}`);
}

async function quit() {
  const busy = state.tasks.some((task) => task.state === "queued" || task.state === "running");
  if (!confirm(busy ? "还有任务没做完，退出会中断它们。确定退出？" : "退出视频转谱？")) return;
  await api("quit", { json: {} }).catch(() => {});
  document.body.replaceChildren(h("main", {}, h("section", { class: "card" }, h("h2", {}, "视频转谱已退出"), h("p", { class: "muted" }, "可以关闭这个页面了。再用时重新打开 video2score。"))));
}

// ---------------------------------------------------------------- Startup

function init() {
  $("#convert-form").addEventListener("submit", startConvert);
  $("#source").addEventListener("input", () => { if ($("#source").value.trim()) chooseFile(null); });
  const drop = $("#drop");
  drop.addEventListener("click", () => $("#file").click());
  drop.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") $("#file").click(); });
  $("#file").addEventListener("change", () => chooseFile($("#file").files[0]));
  drop.addEventListener("dragover", (event) => { event.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (event) => {
    event.preventDefault();
    drop.classList.remove("over");
    if (event.dataTransfer.files.length) chooseFile(event.dataTransfer.files[0]);
  });
  // Prevent the browser from opening a dropped video file outside the drop zone.
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());
  $("#login-button").addEventListener("click", openLogin);
  $("#empty-trash").addEventListener("click", emptyTrash);
  $("#clear-cache").addEventListener("click", clearCache);
  $("#check-update").addEventListener("click", checkUpdate);
  $("#job-search").addEventListener("input", renderJobs);
  $("#job-pending").addEventListener("change", renderJobs);
  $("#quit-button").addEventListener("click", quit);
  for (const button of document.querySelectorAll("[data-close]")) button.addEventListener("click", () => button.closest("dialog").close());
  refreshState();
  refreshJobs();
  // Poll every second while tasks are active, and every 5 seconds when idle.
  let tick = 0;
  setInterval(() => {
    tick += 1;
    if (lastActive.size > 0 || tick % 5 === 0) refreshState();
  }, 1000);
}

init();
