const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));

const cacheWorkbenchFileQueries = {
  sell_point: { label: "sell_point.json", existsKey: "exists" },
  original_params: { label: "original_params.json", existsKey: "original_params_exists" },
  raw: { label: "raw.json", existsKey: "raw_exists" },
  compressed: { label: "compressed.json", existsKey: "compressed_exists" },
  strict_qa: { label: "strict_qa.json", existsKey: "strict_qa_exists" },
};

const state = {
  apiBase: localStorage.getItem("aiLiveRag.apiBase") || "http://127.0.0.1:8001",
  industry: "real_estate",
  mode: "single",
  inputMode: "form",
  messages: [],
  lastPayload: null,
  lastJob: null,
  pollTimer: null,
  jobStartedAt: 0,
  history: JSON.parse(localStorage.getItem("aiLiveRag.history") || "[]"),
  v2Scopes: [],
  v2DownloadFailures: [],
  v2SelectedUploadScopeIds: [],
  directInspectTaskId: "",
  directInspectPollTimer: null,
  directInspectPollingInFlight: false,
  directInspectPollFailureCount: 0,
  qqPrompt: null,
  llmModels: [],
  cacheWorkbench: {
    presets: [],
    environments: [],
    sourceDir: localStorage.getItem("aiLiveRag.cacheWorkbench.sourceDir") || "",
    constructApiBase: localStorage.getItem("aiLiveRag.cacheWorkbench.constructApiBase") || "http://127.0.0.1:8001",
    missingFileKey: localStorage.getItem("aiLiveRag.cacheWorkbench.missingFileKey") || "sell_point",
    onlyMissingFile: localStorage.getItem("aiLiveRag.cacheWorkbench.onlyMissingFile") === "true",
    records: [],
    filteredRecords: [],
    selectedScopeIds: [],
    failures: JSON.parse(localStorage.getItem("aiLiveRag.cacheWorkbench.failures") || "[]"),
    statusByScope: {},
  },
};

const envSelect = $("#envSelect");
const apiBaseInput = $("#apiBaseInput");
const payloadEditor = $("#payloadEditor");
const payloadStats = $("#payloadStats");
const chatLog = $("#chatLog");
let scopeIndustryLookupTimer = null;
let scopeIndustryLookupSequence = 0;

const industryLabels = {
  real_estate: "房地产",
  automotive: "汽车",
  photography: "摄影",
  general: "通用行业",
};

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.add("is-visible");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => toast.classList.remove("is-visible"), 2600);
}

function truncate(value, size = 36) {
  const text = String(value || "");
  return text.length > size ? `${text.slice(0, size)}...` : text || "无";
}

function pretty(value) {
  return JSON.stringify(value, null, 2);
}

function frontendApiUrl(path) {
  const normalizedPath = String(path || "");
  if (location.protocol === "file:") {
    return `http://127.0.0.1:5173${normalizedPath}`;
  }
  return normalizedPath;
}

function createUuid() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  if (globalThis.crypto?.getRandomValues) {
    const bytes = new Uint8Array(16);
    globalThis.crypto.getRandomValues(bytes);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
  }
  const template = "xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx";
  return template.replace(/[xy]/g, (char) => {
    const rand = Math.floor(Math.random() * 16);
    const value = char === "x" ? rand : (rand & 0x3) | 0x8;
    return value.toString(16);
  });
}

function createScopeId() {
  return createUuid().toUpperCase();
}

function saveHistory(entry) {
  const saved = { id: createUuid(), ...entry, time: new Date().toLocaleString() };
  state.history.unshift(saved);
  state.history = state.history.slice(0, 30);
  localStorage.setItem("aiLiveRag.history", JSON.stringify(state.history));
  renderHistory();
  return saved;
}

function getHeaders() {
  return {
    "content-type": "application/json",
    "x-ai-live-rag-target": state.apiBase,
  };
}

async function apiFetch(path, options = {}) {
  const timeoutMs = options.timeoutMs || 60000;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  let response;
  try {
    response = await fetch(`/api${path}`, {
      ...options,
      signal: controller.signal,
      headers: {
        ...getHeaders(),
        "x-ai-live-rag-timeout": String(timeoutMs),
        ...(options.headers || {}),
      },
    });
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error(`请求超时（${Math.round(timeoutMs / 1000)}秒）`);
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }

  const text = await response.text();
  let data = text;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { raw: text };
  }

  if (!response.ok) {
    const detail = typeof data === "object" ? data.err_details || data.msg || response.statusText : response.statusText;
    throw new Error(detail);
  }
  return data;
}

async function frontendFetch(path, options = {}) {
  const timeoutMs = options.timeoutMs || 30000;
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(frontendApiUrl(path), {
    ...options,
      signal: controller.signal,
    });
    return await response.json();
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error(`请求超时（${Math.round(timeoutMs / 1000)}秒）`);
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

function setStatus(element, value) {
  element.textContent = value;
  element.className = `status ${String(value || "idle").toLowerCase()}`;
}

function updateMetrics() {
  $("#currentScopeMetric").textContent = truncate($("#answerScopeInput").value || state.lastJob?.scope_id, 34);
  $("#currentJobMetric").textContent = truncate(state.lastJob?.job_id, 34);
  $("#modeMetric").textContent = state.mode === "single" ? "单轮" : state.mode === "multi" ? "多轮" : "主动提问";
  $("#targetMetric").textContent = state.apiBase.replace(/^https?:\/\//, "");
}

function trimMessages(messages, maxRounds = 5) {
  if (!Array.isArray(messages) || !messages.length) return [];
  let userCount = 0;
  let startIndex = 0;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    if (messages[i]?.role === "user") userCount += 1;
    if (userCount > maxRounds) {
      startIndex = i + 1;
      break;
    }
  }
  return startIndex > 0 ? messages.slice(startIndex) : messages;
}

function trimMultiMessages(maxRounds = 5) {
  state.messages = trimMessages(state.messages || [], maxRounds);
}

function shouldSkipPersistMultiTurn(type) {
  const normalized = String(type || "").trim().toLowerCase();
  return normalized === "点位" || normalized === "其他" || normalized === "location" || normalized === "other";
}

function isDeepSeekModel(model) {
  return String(model || "").trim().toLowerCase().startsWith("deepseek");
}

function getDeepSeekPlainAssistantMessage(data) {
  const content = data?.answer;
  if (typeof content !== "string" || !content.trim()) {
    return null;
  }
  return { role: "assistant", content: content.trim() };
}

function syncApiBase(value) {
  state.apiBase = String(value || "").trim().replace(/\/$/, "");
  apiBaseInput.value = state.apiBase;
  localStorage.setItem("aiLiveRag.apiBase", state.apiBase);
  updateMetrics();
  scheduleScopeIndustryLookup(0);
}

function isLocalApiBase() {
  try {
    const hostname = new URL(state.apiBase).hostname;
    return ["127.0.0.1", "0.0.0.0", "localhost", "[::1]"].includes(hostname);
  } catch {
    return false;
  }
}

function renderScopeIndustryHint(message, variant = "muted") {
  const hint = $("#scopeIndustryHint");
  hint.hidden = !isLocalApiBase();
  hint.textContent = message;
  hint.className = `scope-industry-hint is-${variant}`;
}

async function lookupScopeIndustry() {
  const sequence = ++scopeIndustryLookupSequence;
  const scopeId = $("#answerScopeInput").value.trim();
  updateMetrics();
  if (!isLocalApiBase()) {
    renderScopeIndustryHint("");
    return;
  }
  if (!scopeId) {
    renderScopeIndustryHint("输入 scope_id 后读取本地缓存行业");
    return;
  }

  renderScopeIndustryHint("正在读取本地缓存行业...");
  try {
    const result = await frontendFetch(`/frontend-api/local-scope-industry?scope_id=${encodeURIComponent(scopeId)}`);
    if (sequence !== scopeIndustryLookupSequence) return;
    if (result.code !== 0) throw new Error(result.err_details || result.msg || "行业读取失败");
    const industry = String(result.data?.industry || "").trim();
    const label = industryLabels[industry];
    renderScopeIndustryHint(`所属行业：${label ? `${label}（${industry}）` : industry}`, "success");
  } catch (error) {
    if (sequence !== scopeIndustryLookupSequence) return;
    renderScopeIndustryHint(`未识别行业：${error.message}`, "error");
  }
}

function scheduleScopeIndustryLookup(delay = 300) {
  clearTimeout(scopeIndustryLookupTimer);
  scopeIndustryLookupTimer = setTimeout(lookupScopeIndustry, delay);
}

function switchPanel(panelId) {
  $$(".nav-item").forEach((button) => button.classList.toggle("is-active", button.dataset.panel === panelId));
  $$(".panel").forEach((panel) => panel.classList.toggle("is-active", panel.id === panelId));
}

function currentPayloadStats(payload) {
  const qaCount = (payload.qa_groups || []).reduce((sum, group) => sum + ((group.dialogues || []).length), 0);
  const locCount = (payload.locations || []).length;
  const roundCount = (payload.round_groups || []).length;
  return `${payload.industry || "unknown"} | QA ${qaCount} | 点位 ${locCount} | 循环分组 ${roundCount}`;
}

function setPayload(payload) {
  payloadEditor.value = pretty(payload);
  payloadStats.textContent = currentPayloadStats(payload);
}

function fallbackPayload(industry) {
  const scopeId = createScopeId();
  if (industry === "automotive") {
    return {
      industry: "automotive",
      scope_id: scopeId,
      live_subjects: "运营主体：零跑汽车",
      base_dialogue: [
        { id: createUuid(), type: 1, content: "欢迎来到零跑汽车直播间，今天为大家讲解车型配置和直播间福利。", need_rewrite: 1 },
        { id: createUuid(), type: 6, content: "老板，具体价格和金融方案可以点小风车预约，顾问下播后一对一给您核算。", need_rewrite: 1 },
      ],
      round_groups: [
        {
          id: createUuid(),
          name: "循环话术",
          dialogues: [{ id: createUuid(), type: 7, content: "需要报价扣 1，需要试驾扣 2，主播给您安排。", need_rewrite: 1 }],
        },
      ],
      locations: [
        {
          id: createUuid(),
          name: "C11 车头",
          trigger_words: "C11,车头",
          dialogues: [{ id: createUuid(), type: 9, content: "C11 车头设计稳重大气，适合家用 SUV 场景。", need_rewrite: 1 }],
        },
      ],
      qa_groups: [
        {
          id: createUuid(),
          name: "通用",
          dialogues: [{ id: createUuid(), question: "价格多少", answer: "具体看车型和配置，您点小风车留资，顾问给您发底价单。", need_rewrite: 1 }],
        },
      ],
      industry_knowledge_db: { version: 1, source: "frontend_minimal_template", models: [] },
    };
  }
  if (industry === "photography") {
    return {
      industry: "photography",
      scope_id: scopeId,
      live_subjects: "运营主体：光影印记摄影",
      base_dialogue: [
        { id: createUuid(), type: 1, content: "欢迎来到光影印记摄影直播间！专注人像摄影八年，婚纱/写真/亲子照全品类服务。", need_rewrite: 1 },
        { id: createUuid(), type: 6, content: "拍摄问题打在公屏上，也可点击小风车领取套餐资料和客片案例。", need_rewrite: 1 },
      ],
      round_groups: [
        {
          id: createUuid(),
          name: "直播间介绍",
          dialogues: [{ id: createUuid(), type: 7, content: "专业摄影师一对一服务，不满意无条件重拍，八年老店口碑保障。", need_rewrite: 1 }],
        },
      ],
      locations: [
        {
          id: createUuid(),
          name: "婚纱样片展示",
          trigger_words: "婚纱照,婚纱,结婚照",
          dialogues: [{ id: createUuid(), type: 9, content: "最新婚纱样片，韩式清新、中式复古、欧式宫廷多种风格可选。", need_rewrite: 1 }],
        },
      ],
      qa_groups: [
        {
          id: createUuid(),
          name: "通用",
          dialogues: [{ id: createUuid(), question: "什么价位", answer: "不同套餐价格不同，写真几百到几千，婚纱几千到上万，点小风车领取报价单。", need_rewrite: 1 }],
        },
      ],
    };
  }
  if (industry === "general") {
    return {
      industry: "general",
      scope_id: scopeId,
      live_subjects: "运营主体：极选好物",
      base_dialogue: [
        { id: createUuid(), type: 1, content: "欢迎各位家人们来到极选好物官方直播间！今天给大家带来品牌直供的品质好物。", need_rewrite: 1 },
        { id: createUuid(), type: 6, content: "家人们有任何问题打在公屏上，也可以点击下方小黄车查看商品详情哦。", need_rewrite: 1 },
      ],
      round_groups: [
        {
          id: createUuid(),
          name: "直播间介绍",
          dialogues: [{ id: createUuid(), type: 7, content: "咱们今天的产品品类丰富，品质有保障，售后一对一服务，让您买得放心用得安心。", need_rewrite: 1 }],
        },
      ],
      locations: [
        {
          id: createUuid(),
          name: "产品展示区",
          trigger_words: "产品,商品,看看",
          dialogues: [{ id: createUuid(), type: 9, content: "家人们看过来！这一款做工精致，功能实用，性价比非常高。", need_rewrite: 1 }],
        },
      ],
      qa_groups: [
        {
          id: createUuid(),
          name: "通用",
          dialogues: [{ id: createUuid(), question: "价格多少", answer: "今天直播间福利价已经给大家打在小黄车上了，您可以直接点进去看哦。", need_rewrite: 1 }],
        },
      ],
    };
  }
  return {
    industry: "real_estate",
    scope_id: scopeId,
    live_subjects: "运营主体：中海地产",
    base_dialogue: [
      { id: createUuid(), type: 1, content: "欢迎来到项目官方直播间，今天带大家了解项目区位、产品和样板间亮点。", need_rewrite: 1 },
      { id: createUuid(), type: 6, content: "家人们有问题可以打在公屏上，感兴趣也可以点击小风车预约到访。", need_rewrite: 1 },
    ],
    round_groups: [
      {
        id: createUuid(),
        name: "直播间介绍",
        dialogues: [{ id: createUuid(), type: 7, content: "项目位于核心板块，适合改善家庭关注。", need_rewrite: 1 }],
      },
    ],
    locations: [
      {
        id: createUuid(),
        name: "厨房",
        trigger_words: "厨房,做饭的地方",
        dialogues: [{ id: createUuid(), type: 9, content: "厨房采用精装交付，动线顺手，适合家庭日常使用。", need_rewrite: 1 }],
      },
    ],
    qa_groups: [
      {
        id: createUuid(),
        name: "通用",
        dialogues: [{ id: createUuid(), question: "项目位置在哪里", answer: "项目位于核心生活区，具体位置可以点击小风车预约获取资料。", need_rewrite: 1 }],
      },
    ],
  };
}

async function loadSamplePayload() {
  const loadButton = $("#loadSampleBtn");
  const originalText = loadButton.textContent;
  loadButton.disabled = true;
  loadButton.textContent = "加载中";
  $$("[data-industry]").forEach((button) => (button.disabled = true));
  payloadStats.textContent = `正在加载 ${state.industry} 示例...`;
  try {
    const result = await frontendFetch(`/frontend-api/sample-payload?industry=${state.industry}`, { timeoutMs: 45000 });
    if (result.code !== 0) throw new Error(result.err_details || result.msg);
    setPayload(result.data.payload);
    showToast(`已加载 ${state.industry} 示例数据`);
  } catch (error) {
    setPayload(fallbackPayload(state.industry));
    showToast(`已加载最小模板：${error.message}`);
  } finally {
    loadButton.disabled = false;
    loadButton.textContent = originalText;
    $$("[data-industry]").forEach((button) => (button.disabled = false));
  }
}

function parsePayloadEditor() {
  try {
    const payload = JSON.parse(payloadEditor.value);
    payloadStats.textContent = currentPayloadStats(payload);
    return payload;
  } catch (error) {
    payloadStats.textContent = "JSON 格式错误";
    throw error;
  }
}

function normalizeConstructPayload(payload) {
  const normalized = { ...(payload || {}) };
  const industryValue = normalized.industry;
  if (industryValue == null || String(industryValue).trim() === "") {
    normalized.industry = state.industry || "real_estate";
  } else if (typeof industryValue !== "string") {
    normalized.industry = String(industryValue);
  }
  if (!Array.isArray(normalized.base_dialogue)) normalized.base_dialogue = [];
  if (!Array.isArray(normalized.round_groups)) normalized.round_groups = [];
  if (!Array.isArray(normalized.locations)) normalized.locations = [];
  if (!Array.isArray(normalized.qa_groups)) normalized.qa_groups = [];
  if (typeof normalized.live_subjects !== "string") normalized.live_subjects = String(normalized.live_subjects || "");
  return normalized;
}

async function healthCheck() {
  const button = $("#healthBtn");
  const originalText = button.textContent;
  button.disabled = true;
  button.textContent = "检测中";
  $("#sidebarHealth").textContent = "检测中";
  try {
    const result = await apiFetch("/health", { timeoutMs: 8000 });
    const ok = result.code === 0;
    $("#sidebarHealth").textContent = ok ? "正常" : "异常";
    showToast(ok ? "后端服务正常" : "后端返回异常");
    return ok;
  } catch (error) {
    $("#sidebarHealth").textContent = "不可用";
    showToast(`健康检查失败：${error.message}`);
    return false;
  } finally {
    button.disabled = false;
    button.textContent = originalText;
  }
}

async function constructCache() {
  let payload;
  try {
    payload = normalizeConstructPayload(parsePayloadEditor());
  } catch (error) {
    showToast(`JSON 格式错误：${error.message}`);
    return;
  }

  // 优先使用请求体中已有的 scope_id；仅在缺失时才生成。
  const hasScopeId =
    payload.scope_id != null &&
    (typeof payload.scope_id === "string"
      ? payload.scope_id.trim().length > 0
      : String(payload.scope_id).trim().length > 0);
  payload.scope_id = hasScopeId ? payload.scope_id : createScopeId();

  $("#constructBtn").disabled = true;
  $("#constructBtn").textContent = "提交中";
  $("#buildResponse").textContent = "提交中...";
  $("#jobStateResponse").textContent = "{}";
  setStatus($("#jobStatus"), "running");
  state.jobStartedAt = Date.now();

  try {
    const result = await apiFetch("/construct_cache", {
      method: "POST",
      body: JSON.stringify(payload),
      timeoutMs: 60000,
    });
    $("#buildResponse").textContent = pretty(result);

    if (result.code !== 0) throw new Error(result.err_details || result.msg || "construct_cache failed");

    const jobId = result.data?.job_id || "";
    const jobStarted = Boolean(result.data?.job_started ?? jobId);
    state.lastJob = {
      scope_id: payload.scope_id,
      job_id: jobId,
    };
    $("#scopeValue").textContent = payload.scope_id;
    $("#jobValue").textContent = jobId || "未启动";
    $("#answerScopeInput").value = payload.scope_id;
    scheduleScopeIndustryLookup(0);
    saveHistory({ type: "construct_cache", request: payload, response: result });
    updateMetrics();
    if (jobStarted && jobId) {
      startPolling(jobId);
      showToast("构建任务已提交");
    } else {
      setStatus($("#jobStatus"), "error");
      $("#jobStateResponse").textContent = pretty(result.data?.job_error || {});
      showToast("元数据已同步，后台任务未启动");
    }
  } catch (error) {
    setStatus($("#jobStatus"), "error");
    $("#buildResponse").textContent = error.stack || error.message;
    $("#jobStateResponse").textContent = "{}";
    showToast(`提交失败：${error.message}`);
  } finally {
    $("#constructBtn").disabled = false;
    $("#constructBtn").textContent = "提交构建";
  }
}

async function pollJob(jobId = state.lastJob?.job_id) {
  if (!jobId) {
    showToast("没有可查询的 job_id");
    return null;
  }
  const result = await apiFetch(`/get_cache_state?job_id=${encodeURIComponent(jobId)}`, { timeoutMs: 10000 });
  $("#jobStateResponse").textContent = pretty(result);
  const status = result?.data?.status || "unknown";
  setStatus($("#jobStatus"), status);
  $("#jobElapsed").textContent = state.jobStartedAt ? `${Math.round((Date.now() - state.jobStartedAt) / 1000)}s` : "0s";
  if (["finished", "error"].includes(status)) stopPolling();
  return result;
}

function startPolling(jobId) {
  stopPolling();
  pollJob(jobId).catch((error) => showToast(`查询失败：${error.message}`));
  state.pollTimer = setInterval(() => {
    pollJob(jobId).catch((error) => {
      stopPolling();
      setStatus($("#jobStatus"), "error");
      showToast(`轮询失败：${error.message}`);
    });
  }, 3000);
}

function stopPolling() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = null;
}

function showHistoryResponse(historyId) {
  const item = state.history.find((entry) => entry.id === historyId);
  if (!item) {
    showToast("未找到对应的历史响应");
    return;
  }
  const rendered = pretty(item.response || {});
  $("#answerResponse").textContent = rendered;
}

function addMessage(role, content, options = {}) {
  const node = document.createElement("div");
  node.className = `message ${role}`;
  node.textContent = content;
  if (options.historyId) {
    node.dataset.historyId = options.historyId;
    node.title = "点击查看该条历史响应";
    node.style.cursor = "pointer";
  }
  chatLog.append(node);
  chatLog.scrollTop = chatLog.scrollHeight;
}

function resetAnswerDebugPanel() {
  state.messages = [];
  state.lastPayload = null;
  $("#questionInput").value = "";
  chatLog.innerHTML = "";
  setStatus($("#answerType"), "idle");
  $("#answerText").textContent = "";
  $("#answerLocation").textContent = "";
  $("#answerResponse").textContent = "";
  updateMetrics();
}

function parseInteractionGuidesInput(value) {
  return String(value || "")
    .split(/\r?\n/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function buildAnswerPayload(question, basePayload) {
  let payload;
  if (basePayload && typeof basePayload === "object") {
    // JSON 模式：以粘贴的入参 JSON 为基础，避免逐字段重复填写
    payload = { ...basePayload };
  } else {
    // 表单模式：根据左侧字段构造 payload
    const userNickName = $("#nickInput").value.trim();
    const locationDialogueId = $("#locationDialogueInput").value.trim();
    const loopDialogueId = $("#loopDialogueInput").value.trim();
    // 读取 loop_dialogue / location_dialogue 对应的 timestamp，允许为空字符串
    const loopDialogueTimestamp = $("#loopDialogueTimestampInput").value.trim();
    const locationDialogueTimestamp = $("#locationDialogueTimestampInput").value.trim();
    const interactionGuides = parseInteractionGuidesInput($("#interactionGuidesInput").value);
    payload = {
      scope_id: $("#answerScopeInput").value.trim(),
      model: $("#answerModelSelect").value,
      live_context: {
        loop_dialogue: {
          timestamp: loopDialogueTimestamp,
          id: loopDialogueId,
        },
        location_dialogue: {
          timestamp: locationDialogueTimestamp,
          id: locationDialogueId,
        },
        interaction_guides: interactionGuides,
      },
    };
    // 用户未填写 nick 时，不强行注入默认值，让后端走自身默认或空字符串逻辑。
    if (userNickName) payload.user_nick_name = userNickName;
  }

  if (state.mode === "multi") {
    // 多轮模式仍由 state.messages 维护上下文，覆盖 JSON 中的 messages
    state.messages.push({ role: "user", content: question });
    trimMultiMessages(5);
    payload.messages = state.messages;
    delete payload.question;
  } else {
    // 单轮/主动提问模式：聊天框输入的 question 优先级最高
    if (question) payload.question = question;
    delete payload.messages;
  }

  if (state.mode === "proactive") {
    payload.proactive_trigger_reason = "manual_trigger";
    if (!payload.question) payload.question = question || "请根据当前直播间上下文主动提问";
  }
  return payload;
}

async function sendAnswer() {
  const question = $("#questionInput").value.trim();
  let basePayload = null;
  if (state.inputMode === "json") {
    // JSON 模式：必须粘贴完整入参 JSON
    const jsonText = $("#answerJsonInput").value.trim();
    if (!jsonText) {
      showToast("请粘贴入参 JSON");
      return;
    }
    try {
      const parsed = JSON.parse(jsonText);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        showToast("入参 JSON 必须是对象");
        return;
      }
      basePayload = parsed;
    } catch (err) {
      showToast("入参 JSON 解析失败：" + err.message);
      return;
    }
  } else if (!$("#answerScopeInput").value.trim()) {
    // 表单模式：scope_id 必填
    showToast("请先填写 scope_id");
    return;
  }
  // question：优先聊天框输入，其次 JSON 中的 question
  const effectiveQuestion = question || (basePayload && basePayload.question) || "";
  if (!effectiveQuestion && state.mode !== "proactive") {
    showToast("请输入用户问题或在 JSON 中提供 question");
    return;
  }

  const displayQuestion = effectiveQuestion || "主动提问触发";
  addMessage("user", displayQuestion);
  $("#questionInput").value = "";
  $("#sendAnswerBtn").disabled = true;

  const payload = buildAnswerPayload(displayQuestion, basePayload);
  state.lastPayload = payload;
  $("#answerResponse").textContent = "请求中...";

  try {
    const result = await apiFetch("/answer", {
      method: "POST",
      body: JSON.stringify(payload),
      timeoutMs: 60000,
    });
    $("#answerResponse").textContent = pretty(result);
    const historyEntry = saveHistory({ type: "answer", request: payload, response: result });

    if (result.code !== 0) throw new Error(result.err_details || result.msg || "answer failed");

    const data = result.data || {};
    setStatus($("#answerType"), data.type || "unknown");
    $("#answerText").textContent = data.answer || "(空回复)";
    $("#answerLocation").textContent = data.location ? `点位：${data.location}` : "";

    if (state.mode === "multi") {
      if (shouldSkipPersistMultiTurn(data.type)) {
        // 点位/其他意图不进入下一次多轮 messages，上面已入栈的用户问题也回退掉。
        if (state.messages.at(-1)?.role === "user") state.messages.pop();
      } else if (isDeepSeekModel(payload.model)) {
        const assistantMessage = getDeepSeekPlainAssistantMessage(data);
        if (assistantMessage) {
          state.messages.push(assistantMessage);
        } else if (state.messages.at(-1)?.role === "user") {
          state.messages.pop();
          showToast("DeepSeek 未返回纯文本历史，本轮未写入多轮上下文");
        }
        trimMultiMessages(5);
      } else if (data.answer) {
        state.messages.push({ role: "assistant", content: data.answer });
        trimMultiMessages(5);
      }
    }
    addMessage("assistant", data.answer || "(空回复)", { historyId: historyEntry.id });
    updateMetrics();
  } catch (error) {
    $("#answerResponse").textContent = error.stack || error.message;
    if (state.mode === "multi" && state.messages.at(-1)?.role === "user") state.messages.pop();
    addMessage("meta", `请求失败：${error.message}`);
    showToast(`问答失败：${error.message}`);
  } finally {
    $("#sendAnswerBtn").disabled = false;
  }
}

function parseQqMessagesInput(value) {
  const raw = String(value || "").trim();
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    const list = Array.isArray(parsed) ? parsed : parsed?.messages;
    if (Array.isArray(list)) {
      return list
        .map((item) => {
          if (typeof item === "string") return { role: "user", content: item.trim() };
          const role = item?.role === "assistant" ? "assistant" : "user";
          const content = String(item?.content || "").trim();
          return content ? { role, content } : null;
        })
        .filter(Boolean);
    }
  } catch {
    // Fall through to line parser.
  }

  return raw
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const match = line.match(/^(user|assistant|用户|助手|主播|模型)\s*[:：]\s*(.+)$/i);
      if (!match) return { role: "user", content: line };
      const role = /assistant|助手|主播|模型/i.test(match[1]) ? "assistant" : "user";
      return { role, content: match[2].trim() };
    })
    .filter((item) => item.content);
}

function renderQqQaPairs(qaPairs = [], targetSelector = "#qqQaList") {
  const container = $(targetSelector);
  if (!qaPairs.length) {
    container.textContent = "暂无 QA 对";
    return;
  }
  const itemClass = targetSelector === "#qqQaList" ? "qq-qa-item" : "qq-match-item";
  container.innerHTML = qaPairs
    .map(
      (item) => `
        <article class="${itemClass}">
          <strong>#${item.index}</strong>
          ${escapeHtml(item.question || "")}
          <small>${escapeHtml(item.group || "未分组")}${item.answer ? `｜A: ${escapeHtml(truncate(item.answer, 90))}` : ""}</small>
        </article>
      `,
    )
    .join("");
}

function resetQqResult() {
  setStatus($("#qqResultStatus"), "idle");
  $("#qqResultText").textContent = "等待发送";
  $("#qqLatencyText").textContent = "";
  $("#qqMatchedList").textContent = "暂无";
  $("#qqLocalStrongList").textContent = "暂无";
  $("#qqModelMatchedList").textContent = "暂无";
  $("#qqModelResponse").textContent = "{}";
}

function renderQqPrompt(data) {
  state.qqPrompt = data;
  $("#qqScriptMetric").textContent = truncate(data.script_id, 34);
  $("#qqQaMetric").textContent = String(data.qa_count || 0);
  $("#qqCommentMetric").textContent = truncate(data.user_comment, 34);
  $("#qqModelMetric").textContent = data.model || "";
  $("#qqCommentsBox").textContent = pretty({
    script_id: data.script_id,
    user_comment: data.user_comment,
    conversation_history: data.conversation_history || [],
  });
  renderQqQaPairs(data.qa_pairs || []);
  $("#qqSystemPromptBox").value = data.system_prompt || "";
  $("#qqUserPromptBox").value = data.user_prompt || "";
  $("#qqFullPromptBox").textContent = pretty(data.llm_request || {});
  resetQqResult();
}

function buildQqRequestPayload() {
  return {
    script_id: $("#qqScriptIdInput").value.trim(),
    model: $("#qqModelInput").value.trim() || "qwen3-4b-instruct-2507",
    max_tokens: Number($("#qqMaxTokensInput").value || 256),
    question_limit: Number($("#qqQuestionLimitInput").value || 0),
    messages: parseQqMessagesInput($("#qqCommentsInput").value),
  };
}

async function buildQqPrompt() {
  const button = $("#qqBuildPromptBtn");
  const originalText = button.textContent;
  button.disabled = true;
  button.textContent = "构造中";
  try {
    const payload = buildQqRequestPayload();
    if (!payload.script_id) throw new Error("请填写脚本 ID");
    if (!payload.messages.length) throw new Error("请填写用户评论");
    const result = await frontendFetch("/frontend-api/qq-match/build-prompt", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
      timeoutMs: 45000,
    });
    if (result.code !== 0) throw new Error(result.err_details || result.msg || "构造失败");
    renderQqPrompt(result.data);
    saveHistory({ type: "qq_match_build_prompt", request: payload, response: result });
    showToast("Prompt 已构造完成");
  } catch (error) {
    showToast(`构造 Prompt 失败：${error.message}`);
    $("#qqFullPromptBox").textContent = error.stack || error.message;
  } finally {
    button.disabled = false;
    button.textContent = originalText;
  }
}

async function sendQqPromptToModel() {
  if (!state.qqPrompt?.llm_request) {
    showToast("请先构造 Prompt");
    return;
  }

  const button = $("#qqSendModelBtn");
  const originalText = button.textContent;
  button.disabled = true;
  button.textContent = "发送中";
  setStatus($("#qqResultStatus"), "running");
  $("#qqResultText").textContent = "模型推理中...";
  $("#qqModelResponse").textContent = "请求中...";

  const payload = {
    api_base: state.apiBase,
    script_id: state.qqPrompt.script_id,
    user_comment: state.qqPrompt.user_comment,
    qa_pairs: state.qqPrompt.qa_pairs,
    llm_request: state.qqPrompt.llm_request,
    timeout_ms: 45000,
  };

  try {
    const result = await frontendFetch("/frontend-api/qq-match/send", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
      timeoutMs: 60000,
    });
    if (result.code !== 0) throw new Error(result.err_details || result.msg || "发送失败");
    const data = result.data || {};
    setStatus($("#qqResultStatus"), "ok");
    $("#qqResultText").textContent =
      `final=${pretty(data.matched_indices || [])}｜list1=${pretty(data.local_strong_indices || [])}｜list2=${pretty(data.model_matched_source_indices || data.model_matched_indices || [])}`;
    $("#qqLatencyText").textContent =
      `total=${data.latency_ms || 0}ms｜local=${data.local_signal_latency_ms || 0}ms｜model_call=${data.model_call_latency_ms || 0}ms｜overhead=${data.overhead_ms || 0}ms｜model=${data.model || ""}`;
    renderQqQaPairs(data.matched_qa_pairs || [], "#qqMatchedList");
    renderQqQaPairs(data.local_strong_qa_pairs || [], "#qqLocalStrongList");
    renderQqQaPairs(data.model_matched_qa_pairs || [], "#qqModelMatchedList");
    $("#qqModelResponse").textContent = pretty(data);
    saveHistory({ type: "qq_match_send_model", request: payload, response: result });
    showToast("模型返回完成");
  } catch (error) {
    setStatus($("#qqResultStatus"), "error");
    $("#qqResultText").textContent = `发送失败：${error.message}`;
    $("#qqLatencyText").textContent = "";
    $("#qqModelResponse").textContent = error.stack || error.message;
    showToast(`发送到模型失败：${error.message}`);
  } finally {
    button.disabled = false;
    button.textContent = originalText;
  }
}

function renderHistory() {
  const list = $("#historyList");
  if (!state.history.length) {
    list.innerHTML = `<div class="history-item"><header><strong>暂无记录</strong><span></span></header><pre>发送请求后会出现在这里。</pre></div>`;
    return;
  }
  list.innerHTML = "";
  for (const item of state.history) {
    const node = document.createElement("article");
    node.className = "history-item";
    node.innerHTML = `
      <header>
        <strong>${item.type}</strong>
        <span>${item.time}</span>
      </header>
      <pre>${escapeHtml(pretty({ request: item.request, response: item.response }))}</pre>
    `;
    list.append(node);
  }
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function normalizeModelOptions(models) {
  const raw = Array.isArray(models) ? models : [];
  const seen = new Set();
  return raw
    .map((item) => {
      if (typeof item === "string") return { name: item.trim(), vendor: "" };
      return {
        name: String(item?.name || "").trim(),
        vendor: String(item?.vendor || "").trim(),
      };
    })
    .filter((item) => {
      if (!item.name || seen.has(item.name)) return false;
      seen.add(item.name);
      return true;
    });
}

function renderModelDatalist(selector, models) {
  const datalist = $(selector);
  if (!datalist) return;
  datalist.innerHTML = models
    .map((item) => `<option value="${escapeHtml(item.name)}"${item.vendor ? ` label="${escapeHtml(item.vendor)}"` : ""}></option>`)
    .join("");
}

function renderModelSelect(selector, models) {
  const select = $(selector);
  if (!select) return;
  const selectedModel = select.value;
  select.innerHTML = models
    .map((item) => `<option value="${escapeHtml(item.name)}">${escapeHtml(item.name)}${item.vendor ? ` (${escapeHtml(item.vendor)})` : ""}</option>`)
    .join("");
  select.value = models.some((item) => item.name === selectedModel)
    ? selectedModel
    : "my-openai-model-gpt-5.4";
}

async function loadUnifiedModelOptions() {
  try {
    const result = await frontendFetch("/frontend-api/llm-models", { timeoutMs: 15000 });
    if (result.code !== 0) throw new Error(result.err_details || result.msg || "模型列表加载失败");
    const models = normalizeModelOptions(result.data?.models);
    if (!models.length) throw new Error("模型列表为空");
    state.llmModels = models;
    renderModelSelect("#answerModelSelect", models);
    renderModelDatalist("#qqMatchModelOptions", models);
    renderModelDatalist("#v2IndustryModelOptions", models);
  } catch (error) {
    console.warn("[llm-models] fallback to static datalist:", error);
  }
}

function parseV2ScopeIds() {
  const raw = $("#v2ScopeInput").value.trim();
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) throw new Error("JSON 必须是数组");
    return parsed.map((item) => String(item || "").trim()).filter(Boolean);
  } catch {
    return raw
      .split(/[\n,，\s]+/)
      .map((item) => item.trim().replace(/^["']|["']$/g, ""))
      .filter(Boolean);
  }
}

function parseScopeIdsFromText(raw) {
  const text = String(raw || "").trim();
  if (!text) return [];
  try {
    const parsed = JSON.parse(text);
    if (!Array.isArray(parsed)) throw new Error("JSON must be array");
    return parsed.map((item) => String(item || "").trim()).filter(Boolean);
  } catch {
    return text
      .split(/[\n,，\s]+/)
      .map((item) => item.trim().replace(/^["']|["']$/g, ""))
      .filter(Boolean);
  }
}

function uniqueScopeIds(values) {
  const seen = new Set();
  return (Array.isArray(values) ? values : [])
    .map((item) => String(item || "").trim())
    .filter((item) => {
      if (!item || seen.has(item)) return false;
      seen.add(item);
      return true;
    });
}

function parseDateInputToMs(value) {
  const text = String(value || "").trim();
  if (!text) return null;
  const ms = Date.parse(text.length === 16 ? `${text}:00` : text);
  return Number.isFinite(ms) ? ms : null;
}

function saveCacheWorkbenchPrefs() {
  localStorage.setItem("aiLiveRag.cacheWorkbench.sourceDir", state.cacheWorkbench.sourceDir || "");
  localStorage.setItem("aiLiveRag.cacheWorkbench.constructApiBase", state.cacheWorkbench.constructApiBase || "");
  localStorage.setItem("aiLiveRag.cacheWorkbench.missingFileKey", getCacheWorkbenchMissingFileQuery().key);
  localStorage.setItem("aiLiveRag.cacheWorkbench.onlyMissingFile", String(state.cacheWorkbench.onlyMissingFile));
}

function saveCacheWorkbenchFailures() {
  localStorage.setItem("aiLiveRag.cacheWorkbench.failures", JSON.stringify(state.cacheWorkbench.failures || []));
}

function renderCacheWorkbenchSourceHint(message, variant = "muted") {
  const hint = $("#cwSourceHint");
  if (!hint) return;
  hint.textContent = message;
  hint.className = `scope-industry-hint is-${variant}`;
}

function findCacheWorkbenchPresetByDirectory(directory) {
  const target = String(directory || "").trim().replace(/\/$/, "");
  return state.cacheWorkbench.presets.find((item) => String(item.directory || "").trim().replace(/\/$/, "") === target) || null;
}

function syncCacheWorkbenchSourcePreset() {
  const sourceDir = $("#cwSourcePathInput")?.value.trim() || "";
  const matched = findCacheWorkbenchPresetByDirectory(sourceDir);
  $("#cwSourcePresetSelect").value = matched ? matched.key : "custom";
  if (!sourceDir) {
    renderCacheWorkbenchSourceHint("选择一个来源目录后再扫描", "muted");
    return;
  }
  if (matched) {
    renderCacheWorkbenchSourceHint(
      matched.exists ? `已匹配预设目录：${matched.label}` : `预设目录当前不存在，可直接下载到这里：${matched.label}`,
      matched.exists ? "success" : "error"
    );
    return;
  }
  renderCacheWorkbenchSourceHint(`当前使用自定义目录：${sourceDir}`, "muted");
}

function renderCacheWorkbenchFailureBox() {
  $("#cwFailureBox").textContent = pretty(state.cacheWorkbench.failures || []);
}

function updateCacheWorkbenchSelectionSummary() {
  const selectedIds = uniqueScopeIds(state.cacheWorkbench.selectedScopeIds);
  const filteredIds = new Set((state.cacheWorkbench.filteredRecords || []).map((item) => item.scope_id));
  const visibleSelected = selectedIds.filter((scopeId) => filteredIds.has(scopeId)).length;
  $("#cwSelectedCount").textContent = `已选 ${selectedIds.length} 项`;
  $("#cwVisibleSummary").textContent = `当前筛选 ${state.cacheWorkbench.filteredRecords.length} 项，可见已选 ${visibleSelected} 项`;
}

function syncCacheWorkbenchSelectAllCheckbox() {
  const checkbox = $("#cwSelectAllCheckbox");
  if (!checkbox) return;
  const visibleScopeIds = uniqueScopeIds((state.cacheWorkbench.filteredRecords || []).map((item) => item.scope_id));
  const selectedScopeIds = new Set(uniqueScopeIds(state.cacheWorkbench.selectedScopeIds));
  const visibleSelectedCount = visibleScopeIds.filter((scopeId) => selectedScopeIds.has(scopeId)).length;
  checkbox.disabled = visibleScopeIds.length === 0;
  checkbox.checked = visibleScopeIds.length > 0 && visibleSelectedCount === visibleScopeIds.length;
  checkbox.indeterminate = visibleSelectedCount > 0 && visibleSelectedCount < visibleScopeIds.length;
}

function getCacheWorkbenchMissingFileQuery() {
  const key = String(state.cacheWorkbench.missingFileKey || "sell_point");
  return { key, ...(cacheWorkbenchFileQueries[key] || cacheWorkbenchFileQueries.sell_point) };
}

function isCacheWorkbenchFileMissing(item) {
  const { existsKey } = getCacheWorkbenchMissingFileQuery();
  return Boolean(item.directory_exists) && !item[existsKey];
}

function updateCacheWorkbenchMetrics() {
  const total = state.cacheWorkbench.records.length;
  const filtered = state.cacheWorkbench.filteredRecords.length;
  const selected = uniqueScopeIds(state.cacheWorkbench.selectedScopeIds).length;
  const missingFileQuery = getCacheWorkbenchMissingFileQuery();
  const missingFile = state.cacheWorkbench.filteredRecords.filter(isCacheWorkbenchFileMissing).length;
  const failures = Array.isArray(state.cacheWorkbench.failures) ? state.cacheWorkbench.failures.length : 0;
  $("#cwTotalMetric").textContent = String(total);
  $("#cwFilteredMetric").textContent = String(filtered);
  $("#cwSelectedMetric").textContent = String(selected);
  $("#cwMissingFileMetricLabel").textContent = `缺少 ${missingFileQuery.label}`;
  $("#cwMissingFileMetric").textContent = String(missingFile);
  $("#cwFailureMetric").textContent = String(failures);
  updateCacheWorkbenchSelectionSummary();
}

function renderCacheWorkbenchSellPointCell(item) {
  if (!item.directory_exists && item.archive_exists) {
    return `
      <span class="status idle">待解压</span>
      <small>${escapeHtml(item.archive_name || "tar 包")}</small>
      ${item.reason_detail ? `<small>${escapeHtml(item.reason_detail)}</small>` : ""}
    `;
  }
  const label = !item.exists ? "缺失" : item.has_value ? "有值" : "无值";
  const statusType = item.exists && item.has_value ? "ok" : "error";
  return `
    <span class="status ${statusType}">${label}</span>
    <small>value_count=${Number(item.value_count || 0)}</small>
    ${item.generation_updated_at ? `<small>generation_updated_at=${escapeHtml(item.generation_updated_at)}</small>` : ""}
    ${item.reason ? `<small>${escapeHtml(item.reason)}${item.reason_detail ? `｜${escapeHtml(item.reason_detail)}` : ""}</small>` : ""}
  `;
}

function renderCacheWorkbenchOriginalCell(item) {
  if (!item.directory_exists && item.archive_exists) {
    return `
      <span class="status idle">仅 tar 包</span>
      <small>${escapeHtml(item.archive_relative_path || item.archive_name || "")}</small>
      <small>size=${Number(item.archive_size_bytes || 0)} bytes</small>
    `;
  }
  return `
    <span class="status ${item.original_params_exists ? "ok" : "error"}">${item.original_params_exists ? "已就绪" : "缺失"}</span>
    <small>original_params.json</small>
    <small>raw=${item.raw_exists ? "Y" : "N"}｜compressed=${item.compressed_exists ? "Y" : "N"}｜strict_qa=${item.strict_qa_exists ? "Y" : "N"}</small>
    <small>archive=${item.archive_exists ? "Y" : "N"}｜dir=${item.directory_exists ? "Y" : "N"}</small>
  `;
}

function renderCacheWorkbenchStatusCell(scopeId) {
  const info = state.cacheWorkbench.statusByScope[scopeId];
  if (!info) return `<span class="v2-selection-hint">-</span>`;
  return `
    <span class="status ${escapeHtml(info.variant || "idle")}">${escapeHtml(info.label || "待命")}</span>
    ${info.message ? `<small>${escapeHtml(info.message)}</small>` : ""}
  `;
}

function renderCacheWorkbenchScopeCell(item) {
  const locationNotes = [];
  if (item.directory_exists && item.relative_directory) locationNotes.push(item.relative_directory);
  if (item.archive_exists && item.archive_relative_path) locationNotes.push(`archive: ${item.archive_relative_path}`);
  return `
    <strong>${escapeHtml(item.scope_id)}</strong>
    ${locationNotes.map((note) => `<small>${escapeHtml(note)}</small>`).join("")}
  `;
}

function getCacheWorkbenchOperationLabel(operation) {
  return {
    download: "下载",
    extract: "解压",
    rebuild: "重构",
    upload: "上传",
  }[operation] || operation;
}

function renderCacheWorkbenchTable() {
  const tbody = $("#cwScopeTable");
  const records = state.cacheWorkbench.filteredRecords || [];
  if (!records.length) {
    tbody.innerHTML = `<tr><td colspan="7">当前没有匹配到 scope，先扫描数据源或调整时间范围。</td></tr>`;
    updateCacheWorkbenchMetrics();
    syncCacheWorkbenchSelectAllCheckbox();
    return;
  }

  const selected = new Set(uniqueScopeIds(state.cacheWorkbench.selectedScopeIds));
  tbody.innerHTML = records
    .map((item) => {
      const checked = selected.has(item.scope_id) ? "checked" : "";
      return `
        <tr>
          <td><input class="cw-scope-checkbox" type="checkbox" data-scope-id="${escapeHtml(item.scope_id)}" ${checked} /></td>
          <td>${renderCacheWorkbenchScopeCell(item)}</td>
          <td>${escapeHtml(item.generation_updated_at || "-")}</td>
          <td>
            <span class="status ${item.industry ? "ok" : "idle"}">${escapeHtml(item.industry || "unknown")}</span>
            ${item.industry_error ? `<small>${escapeHtml(item.industry_error)}</small>` : ""}
          </td>
          <td>${renderCacheWorkbenchSellPointCell(item)}</td>
          <td>${renderCacheWorkbenchOriginalCell(item)}</td>
          <td>${renderCacheWorkbenchStatusCell(item.scope_id)}</td>
        </tr>
      `;
    })
    .join("");
  updateCacheWorkbenchMetrics();
  syncCacheWorkbenchSelectAllCheckbox();
}

function applyCacheWorkbenchFilters() {
  const startMs = parseDateInputToMs($("#cwStartInput").value);
  const endMs = parseDateInputToMs($("#cwEndInput").value);
  state.cacheWorkbench.filteredRecords = state.cacheWorkbench.records.filter((item) => {
    const updatedAtMs = Number(item.generation_updated_at_ms);
    if (startMs != null && (!Number.isFinite(updatedAtMs) || updatedAtMs < startMs)) return false;
    if (endMs != null && (!Number.isFinite(updatedAtMs) || updatedAtMs > endMs)) return false;
    if (state.cacheWorkbench.onlyMissingFile && !isCacheWorkbenchFileMissing(item)) return false;
    return true;
  });
  const allScopeIds = new Set(state.cacheWorkbench.records.map((item) => item.scope_id));
  state.cacheWorkbench.selectedScopeIds = uniqueScopeIds(state.cacheWorkbench.selectedScopeIds).filter((scopeId) => allScopeIds.has(scopeId));
  renderCacheWorkbenchTable();
}

function setCacheWorkbenchButtonsBusy(isBusy, activeButton = null) {
  [
    $("#cwScanBtn"),
    $("#cwDownloadBtn"),
    $("#cwExtractBtn"),
    $("#cwRebuildBtn"),
    $("#cwUploadBtn"),
    $("#cwSelectVisibleBtn"),
    $("#cwSelectFailedBtn"),
    $("#cwClearSelectionBtn"),
    $("#cwExportFilteredBtn"),
    $("#cwExportFailuresBtn"),
  ].forEach((button) => {
    if (!button) return;
    button.disabled = isBusy;
    button.classList.toggle("is-busy", isBusy && button === activeButton);
  });
}

function setCacheWorkbenchProgress(completed = 0, total = 0, message = "待命") {
  const percent = total > 0 ? Math.round((completed / total) * 100) : 0;
  $("#cwProgressText").textContent = `${percent}%`;
  $("#cwRunningText").textContent = total > 0 ? `${message}｜${completed}/${total}` : message;
  $("#cwProgressBarInner").style.width = `${percent}%`;
}

function setCacheWorkbenchFailures(failures) {
  const sourceDir = $("#cwSourcePathInput").value.trim();
  state.cacheWorkbench.failures = (Array.isArray(failures) ? failures : []).map((item) => ({
    scope_id: String(item.scope_id || "").trim(),
    operation: String(item.operation || "").trim(),
    error: String(item.error || "").trim(),
    index: Number(item.index || 0),
    source_directory: sourceDir,
    recorded_at: new Date().toLocaleString(),
  }));
  saveCacheWorkbenchFailures();
  renderCacheWorkbenchFailureBox();
  updateCacheWorkbenchMetrics();
}

function getCacheWorkbenchEmptySelectionText(operation) {
  if (operation === "download") return "请先输入 scope_id，或勾选已存在目录";
  if (operation === "extract") return "请先勾选待解压项，或输入要解压的 scope_id";
  return "请先勾选目录，或输入要执行的 scope_id";
}

async function loadCacheWorkbenchConfig() {
  const result = await frontendFetch("/frontend-api/cache-workbench/config", { timeoutMs: 15000 });
  if (result.code !== 0) throw new Error(result.err_details || result.msg || "缓存工作台配置加载失败");
  const data = result.data || {};
  state.cacheWorkbench.presets = Array.isArray(data.source_presets) ? data.source_presets : [];
  state.cacheWorkbench.environments = Array.isArray(data.cache_environments) ? data.cache_environments : [];

  $("#cwSourcePresetSelect").innerHTML = [
    ...state.cacheWorkbench.presets.map(
      (item) => `<option value="${escapeHtml(item.key)}">${escapeHtml(item.label)}${item.exists ? "" : "（当前不存在）"}</option>`
    ),
    `<option value="custom">自定义路径</option>`,
  ].join("");

  $("#cwEnvSelect").innerHTML = state.cacheWorkbench.environments
    .map((item) => `<option value="${escapeHtml(item.key)}">${escapeHtml(item.label)}</option>`)
    .join("");

  const defaultPreset =
    state.cacheWorkbench.presets.find((item) => item.key === data.default_source_key) ||
    state.cacheWorkbench.presets.find((item) => item.exists) ||
    state.cacheWorkbench.presets[0] ||
    null;
  if (!state.cacheWorkbench.sourceDir && defaultPreset) {
    state.cacheWorkbench.sourceDir = defaultPreset.directory;
  }
  if (!state.cacheWorkbench.constructApiBase) {
    state.cacheWorkbench.constructApiBase = data.default_construct_api_base || "http://127.0.0.1:8001";
  }

  $("#cwSourcePathInput").value = state.cacheWorkbench.sourceDir || "";
  $("#cwConstructApiInput").value = state.cacheWorkbench.constructApiBase || "http://127.0.0.1:8001";
  const missingFileSelect = $("#cwMissingFileSelect");
  missingFileSelect.value = cacheWorkbenchFileQueries[state.cacheWorkbench.missingFileKey] ? state.cacheWorkbench.missingFileKey : "sell_point";
  state.cacheWorkbench.missingFileKey = missingFileSelect.value;
  $("#cwOnlyMissingFileCheckbox").checked = state.cacheWorkbench.onlyMissingFile;
  if (state.cacheWorkbench.environments.length) {
    $("#cwEnvSelect").value = state.cacheWorkbench.environments[0].key;
  }
  syncCacheWorkbenchSourcePreset();
  renderCacheWorkbenchFailureBox();
  updateCacheWorkbenchMetrics();
  saveCacheWorkbenchPrefs();
}

async function scanCacheWorkbenchSource(activeButton = $("#cwScanBtn")) {
  const sourceDir = $("#cwSourcePathInput").value.trim();
  if (!sourceDir) {
    showToast("请先填写数据来源目录");
    return;
  }

  state.cacheWorkbench.sourceDir = sourceDir;
  saveCacheWorkbenchPrefs();
  setCacheWorkbenchButtonsBusy(true, activeButton);
  setStatus($("#cwTaskStatus"), "running");
  $("#cwTaskText").textContent = "正在扫描数据来源...";
  $("#cwTaskPath").textContent = sourceDir;
  $("#cwResponse").textContent = pretty({ status: "running", sourceDir });

  try {
    const result = await frontendFetch("/frontend-api/cache-workbench/list", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ sourceDir }),
      timeoutMs: 120000,
    });
    if (result.code !== 0) throw new Error(result.err_details || result.msg || "扫描失败");
    const data = result.data || {};
    state.cacheWorkbench.records = Array.isArray(data.records) ? data.records : [];
    state.cacheWorkbench.filteredRecords = [...state.cacheWorkbench.records];
    $("#cwTaskPath").textContent = data.source_directory || sourceDir;
    $("#cwResponse").textContent = pretty(data);
    setStatus($("#cwTaskStatus"), data.source_exists ? "ok" : "finished");
    $("#cwTaskText").textContent = data.source_exists ? `扫描完成，共 ${state.cacheWorkbench.records.length} 个 scope` : "目录当前不存在，可直接下载新 scope 到此目录";
    syncCacheWorkbenchSourcePreset();
    applyCacheWorkbenchFilters();
    setCacheWorkbenchProgress(0, 0, data.source_exists ? "扫描完成" : "目录待创建");
    showToast(data.source_exists ? "数据来源扫描完成" : "目录当前不存在，后续下载时会自动创建");
  } catch (error) {
    setStatus($("#cwTaskStatus"), "error");
    $("#cwTaskText").textContent = `扫描失败：${error.message}`;
    $("#cwResponse").textContent = error.stack || error.message;
    showToast(`扫描失败：${error.message}`);
  } finally {
    setCacheWorkbenchButtonsBusy(false);
  }
}

function collectCacheWorkbenchScopeIds(operation) {
  const manualIds = uniqueScopeIds(parseScopeIdsFromText($("#cwScopeInput").value));
  const selectedIds = uniqueScopeIds(state.cacheWorkbench.selectedScopeIds);
  if (operation === "download") return manualIds.length ? manualIds : selectedIds;
  return selectedIds.length ? selectedIds : manualIds;
}

async function runCacheWorkbenchTask(operation, activeButton, runningText) {
  const sourceDir = $("#cwSourcePathInput").value.trim();
  if (!sourceDir) {
    showToast("请先填写数据来源目录");
    return;
  }
  const scopeIds = collectCacheWorkbenchScopeIds(operation);
  if (!scopeIds.length) {
    showToast(getCacheWorkbenchEmptySelectionText(operation));
    return;
  }

  const timeoutSeconds = Math.max(10, Number($("#cwTimeoutInput").value || 300));
  const constructApiBase = $("#cwConstructApiInput").value.trim() || "http://127.0.0.1:8001";
  state.cacheWorkbench.sourceDir = sourceDir;
  state.cacheWorkbench.constructApiBase = constructApiBase;
  saveCacheWorkbenchPrefs();

  const payload = {
    operation,
    sourceDir,
    scopeIds,
    envKey: $("#cwEnvSelect").value,
    constructApiBase,
    timeoutMs: timeoutSeconds * 1000,
  };
  const liveData = {
    requested_scope_ids: scopeIds,
    failures: [],
    results: [],
    records: state.cacheWorkbench.records,
  };

  setCacheWorkbenchButtonsBusy(true, activeButton);
  setStatus($("#cwTaskStatus"), "running");
  $("#cwTaskText").textContent = runningText;
  $("#cwTaskPath").textContent = sourceDir;
  $("#cwResponse").textContent = pretty({ status: "running", request: payload });
  setCacheWorkbenchProgress(0, scopeIds.length, runningText);
  showToast(runningText);

  try {
    let finalData = null;
    let streamError = null;
    const operationLabel = getCacheWorkbenchOperationLabel(operation);
    await frontendStreamFetch("/frontend-api/cache-workbench/task-stream", payload, timeoutSeconds * 1000 + 15000, (event) => {
      if (event.type === "start") {
        finalData = event.data || finalData;
      } else if (event.type === "progress") {
        $("#cwTaskText").textContent = event.message || runningText;
        setCacheWorkbenchProgress(Number(event.completed || 0), Number(event.total || scopeIds.length), event.message || runningText);
      } else if (event.type === "scope_start") {
        state.cacheWorkbench.statusByScope[event.scope_id] = {
          variant: "running",
          label: "运行中",
          message: `${event.index || 0}/${event.total || scopeIds.length}`,
        };
        renderCacheWorkbenchTable();
      } else if (event.type === "scope_done") {
        const result = event.result || {};
        liveData.results.push(result);
        state.cacheWorkbench.statusByScope[event.scope_id] = {
          variant: result.status === "uploaded" || result.status === "downloaded" || result.status === "extracted" || result.status === "finished" ? "ok" : "finished",
          label: result.status || "完成",
          message: result.job_id ? `job_id=${result.job_id}` : `${event.index || 0}/${event.total || scopeIds.length}`,
        };
        setCacheWorkbenchProgress(Number(event.index || 0), Number(event.total || scopeIds.length), `${operationLabel} 已完成 ${event.scope_id}`);
        renderCacheWorkbenchTable();
      } else if (event.type === "scope_failed") {
        const failure = event.failure || {};
        liveData.failures.push(failure);
        state.cacheWorkbench.statusByScope[failure.scope_id] = {
          variant: "error",
          label: "失败",
          message: failure.error || "",
        };
        setCacheWorkbenchProgress(Number(failure.index || 0), Number(event.total || scopeIds.length), `${operationLabel} 失败 ${failure.scope_id}`);
        renderCacheWorkbenchTable();
      } else if (event.type === "refreshed") {
        if (Array.isArray(event.records)) {
          state.cacheWorkbench.records = event.records;
          state.cacheWorkbench.filteredRecords = [...event.records];
          applyCacheWorkbenchFilters();
        }
        $("#cwTaskPath").textContent = event.source_directory || sourceDir;
      } else if (event.type === "done") {
        finalData = event.data || liveData;
      } else if (event.type === "error") {
        finalData = event.data || liveData;
        streamError = new Error(event.error || "缓存工作台任务失败");
      }
      $("#cwResponse").textContent = pretty(finalData || liveData);
    });

    if (streamError) throw streamError;
    const failures = Array.isArray(finalData?.failures) ? finalData.failures : liveData.failures;
    setCacheWorkbenchFailures(failures);
    if (Array.isArray(finalData?.records)) {
      state.cacheWorkbench.records = finalData.records;
      state.cacheWorkbench.filteredRecords = [...finalData.records];
      applyCacheWorkbenchFilters();
    }
    const finalStatus = failures.length ? (failures.length === scopeIds.length ? "error" : "finished") : "ok";
    setStatus($("#cwTaskStatus"), finalStatus);
    $("#cwTaskText").textContent =
      failures.length > 0
        ? `${operationLabel} 完成，但有 ${failures.length} 项失败`
        : `${operationLabel} 完成，共处理 ${scopeIds.length} 项`;
    setCacheWorkbenchProgress(scopeIds.length, scopeIds.length, `${operationLabel} 完成`);
    saveHistory({ type: `cache_workbench_${operation}`, request: payload, response: { code: 0, data: finalData || liveData } });
    showToast(failures.length ? `${operationLabel} 完成，存在失败项` : `${operationLabel} 执行完成`);
  } catch (error) {
    setStatus($("#cwTaskStatus"), "error");
    $("#cwTaskText").textContent = `执行失败：${error.message}`;
    $("#cwResponse").textContent = error.stack || error.message;
    showToast(`执行失败：${error.message}`);
  } finally {
    setCacheWorkbenchButtonsBusy(false);
  }
}

function csvEscape(value) {
  const text = String(value ?? "");
  const escaped = text.replaceAll('"', '""');
  return /[",\n]/.test(escaped) ? `"${escaped}"` : escaped;
}

function toCsv(rows) {
  return rows.map((row) => row.map(csvEscape).join(",")).join("\n");
}

function downloadCsvAsExcel(filename, rows) {
  const csv = toCsv(rows);
  const bom = "\uFEFF";
  const blob = new Blob([bom + csv], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

function mapScopeToExportRow(item, source) {
  const check = item.industry_check || {};
  return [
    source,
    String(item.scope_id || ""),
    item.has_value ? "有值" : "无值",
    String(item.value_count || 0),
    String(item.reason || ""),
    String(item.reason_detail || ""),
    check.checked ? (check.error ? "失败" : check.matched ? "匹配" : "不匹配") : "未检查",
    String(check.declared_industry || ""),
    String(check.detected_industry || ""),
    String(check.confidence || ""),
    String(check.reason || ""),
    String(check.error || ""),
  ];
}

function exportScopesToExcel(filenamePrefix, source, scopes = [], failures = []) {
  const headers = [
    "来源",
    "scope_id",
    "sell_point状态",
    "值数量",
    "原因",
    "原因详情",
    "行业检查状态",
    "声明行业",
    "识别行业",
    "行业置信度",
    "行业检查说明",
    "行业检查错误",
  ];
  const rows = [headers];
  for (const item of scopes) {
    rows.push(mapScopeToExportRow(item, source));
  }
  for (const fail of failures) {
    rows.push([
      source,
      String(fail.scope_id || ""),
      "失败",
      "0",
      "download_or_inspect_failed",
      "",
      "未检查",
      "",
      "",
      "",
      "",
      String(fail.error || ""),
    ]);
  }
  const stamp = new Date().toISOString().replaceAll(":", "-").replaceAll(".", "-");
  downloadCsvAsExcel(`${filenamePrefix}_${stamp}.csv`, rows);
}

function getCacheWorkbenchSellPointStatus(item) {
  if (!item.directory_exists) return item.archive_exists ? "待解压" : "目录不存在";
  if (!item.exists) return "缺失";
  return item.has_value ? "有值" : "无值";
}

function exportCacheWorkbenchFilteredRecords() {
  const records = state.cacheWorkbench.filteredRecords || [];
  if (!records.length) {
    showToast("当前筛选结果为空，无法导出");
    return;
  }
  const queriedFile = getCacheWorkbenchMissingFileQuery();
  const rows = [
    [
      "scope_id",
      "目录路径",
      "目录状态",
      "generation_updated_at",
      "行业",
      "查询文件",
      "查询文件状态",
      "sell_point状态",
      "sell_point值数量",
      "original_params.json",
      "raw.json",
      "compressed.json",
      "strict_qa.json",
      "记录类型",
      "归档路径",
    ],
    ...records.map((item) => [
      String(item.scope_id || ""),
      String(item.relative_directory || item.extracted_relative_directory || ""),
      item.directory_exists ? "已解压目录" : item.archive_exists ? "仅 tar 包" : "不存在",
      String(item.generation_updated_at || ""),
      String(item.industry || ""),
      queriedFile.label,
      item.directory_exists ? (item[queriedFile.existsKey] ? "存在" : "缺失") : "待解压后检查",
      getCacheWorkbenchSellPointStatus(item),
      String(item.value_count || 0),
      item.original_params_exists ? "存在" : "缺失",
      item.raw_exists ? "存在" : "缺失",
      item.compressed_exists ? "存在" : "缺失",
      item.strict_qa_exists ? "存在" : "缺失",
      String(item.record_kind || ""),
      String(item.archive_relative_path || ""),
    ]),
  ];
  const stamp = new Date().toISOString().replaceAll(":", "-").replaceAll(".", "-");
  downloadCsvAsExcel(`cache_workbench_filtered_${queriedFile.key}_${stamp}.csv`, rows);
  showToast(`已导出 ${records.length} 条当前筛选结果`);
}

function setV2ButtonsBusy(isBusy, activeButton = null) {
  const buttons = [
    $("#v2DownloadBtn"),
    $("#v2DirectInspectBtn"),
    $("#v2InspectBtn"),
    $("#v2UpdateBtn"),
    $("#v2LocalUploadBtn"),
    $("#v2ClearBtn"),
  ];
  buttons.forEach((button) => {
    if (!button) return;
    button.disabled = isBusy;
    button.classList.toggle("is-busy", isBusy && button === activeButton);
  });
}

function getV2FixableScopeIds(scopes = state.v2Scopes) {
  return scopes
    .filter((item) => {
      const check = item.industry_check;
      const detected = String(check?.detected_industry || "").trim();
      return Boolean(check?.checked) && !check?.error && !check?.matched && ["real_estate", "automotive", "general"].includes(detected);
    })
    .map((item) => item.scope_id);
}

function syncV2SelectedScopeIds() {
  const fixable = new Set(getV2FixableScopeIds());
  state.v2SelectedUploadScopeIds = state.v2SelectedUploadScopeIds.filter((scopeId) => fixable.has(scopeId));
}

function updateV2SelectionSummary() {
  $("#v2SelectedCount").textContent = `已选 ${state.v2SelectedUploadScopeIds.length} 项`;
}

function resetV2Panel() {
  setStatus($("#v2TaskStatus"), "idle");
  $("#v2TaskText").textContent = "等待执行";
  $("#v2LocalPath").textContent = "";
  $("#v2Response").textContent = "{}";
  $("#v2RequestedMetric").textContent = "0";
  $("#v2DownloadedMetric").textContent = "0";
  $("#v2HasValueMetric").textContent = "0";
  $("#v2MissingMetric").textContent = "0";
  $("#v2IndustryMismatchMetric").textContent = "0";
  state.v2Scopes = [];
  state.v2DownloadFailures = [];
  state.v2SelectedUploadScopeIds = [];
  updateV2SelectionSummary();
  $("#v2ScopeTable").innerHTML = `<tr><td colspan="6">等待执行</td></tr>`;
}

function renderIndustryCheck(item) {
  const check = item.industry_check;
  const fix = item.local_fix_upload;
  const fixText = fix
    ? `<small>${fix.uploaded ? "本地已修正并上传" : fix.fixed ? `本地已修正，上传失败：${escapeHtml(fix.error || "")}` : `未修正：${escapeHtml(fix.reason || "")}`}</small>`
    : "";
  if (!check?.checked) return `<span class="status">未检查</span>`;
  if (check.error) {
    return `<span class="status error">失败</span><small>${escapeHtml(check.reason || check.error)}</small>${fixText}`;
  }
  return `
    <span class="status ${check.matched ? "ok" : "error"}">${check.matched ? "匹配" : "不匹配"}</span>
    <small>${escapeHtml(check.declared_industry || "unknown")} → ${escapeHtml(check.detected_industry || "unknown")}</small>
    ${check.reason ? `<small>${escapeHtml(check.reason)}</small>` : ""}
    ${fixText}
  `;
}

function isV2ScopeFixable(item) {
  const check = item.industry_check;
  const detected = String(check?.detected_industry || "").trim();
  return Boolean(check?.checked) && !check?.error && !check?.matched && ["real_estate", "automotive", "general"].includes(detected);
}

function renderV2SelectionCell(item) {
  if (!isV2ScopeFixable(item)) return `<span class="v2-selection-hint">-</span>`;
  const checked = state.v2SelectedUploadScopeIds.includes(item.scope_id) ? "checked" : "";
  return `<input class="v2-scope-checkbox" type="checkbox" data-scope-id="${escapeHtml(item.scope_id)}" ${checked} />`;
}

function renderV2Table(scopes, failures = []) {
  const tbody = $("#v2ScopeTable");
  if (!scopes.length && !failures.length) {
    tbody.innerHTML = `<tr><td colspan="6">已完成下载，未执行巡检。</td></tr>`;
    return;
  }
  const rows = [];
  for (const item of scopes) {
    rows.push(`
      <tr>
        <td>${renderV2SelectionCell(item)}</td>
        <td>${escapeHtml(item.scope_id)}</td>
        <td><span class="status ${item.has_value ? "ok" : "error"}">${item.has_value ? "有值" : "无值"}</span></td>
        <td>${Number(item.value_count || 0)}</td>
        <td>${renderIndustryCheck(item)}</td>
        <td>${escapeHtml(item.reason || "")}${item.reason_detail ? `<small>${escapeHtml(item.reason_detail)}</small>` : ""}</td>
      </tr>
    `);
  }
  for (const item of failures) {
    rows.push(`
      <tr>
        <td><span class="v2-selection-hint">-</span></td>
        <td>${escapeHtml(item.scope_id)}</td>
        <td><span class="status error">失败</span></td>
        <td>0</td>
        <td><span class="status">未检查</span></td>
        <td>${escapeHtml(item.error || "下载失败")}</td>
      </tr>
    `);
  }
  tbody.innerHTML = rows.join("");
  updateV2SelectionSummary();
}

function renderDirectInspectTable(scopes = [], failures = []) {
  const tbody = $("#diScopeTable");
  if (!scopes.length && !failures.length) {
    tbody.innerHTML = `<tr><td colspan="5">暂无结果</td></tr>`;
    return;
  }
  const rows = [];
  for (const item of scopes) {
    rows.push(`
      <tr>
        <td>${escapeHtml(item.scope_id)}</td>
        <td><span class="status ${item.has_value ? "ok" : "error"}">${item.has_value ? "有值" : "无值"}</span></td>
        <td>${Number(item.value_count || 0)}</td>
        <td>${renderIndustryCheck(item)}</td>
        <td>${escapeHtml(item.reason || "")}${item.reason_detail ? `<small>${escapeHtml(item.reason_detail)}</small>` : ""}</td>
      </tr>
    `);
  }
  for (const item of failures) {
    rows.push(`
      <tr>
        <td>${escapeHtml(item.scope_id)}</td>
        <td><span class="status error">失败</span></td>
        <td>0</td>
        <td><span class="status">未检查</span></td>
        <td>${escapeHtml(item.error || "巡检失败")}</td>
      </tr>
    `);
  }
  tbody.innerHTML = rows.join("");
}

function updateDirectInspectView(taskData) {
  const data = taskData || {};
  const result = data.result || {};
  const status = String(data.status || "idle");
  setStatus($("#diTaskStatus"), status);
  $("#diStatusMetric").textContent = status;
  $("#diTotalMetric").textContent = String(data.total || 0);
  $("#diCompletedMetric").textContent = String(data.completed || 0);
  $("#diFailedMetric").textContent = String(data.failed || 0);
  $("#diProgressText").textContent = `${Number(data.progress_percent || 0)}%`;
  $("#diRunningText").textContent = `运行中 ${Number(data.running || 0)}`;
  $("#diProgressBarInner").style.width = `${Number(data.progress_percent || 0)}%`;
  if (data.error) {
    $("#diTaskText").textContent = `执行失败并已自动停止：${data.error}`;
  } else if (status.toLowerCase() === "paused") {
    $("#diTaskText").textContent = "任务已暂停，可继续";
  } else {
    $("#diTaskText").textContent = `状态：${status}`;
  }
  $("#diTaskIdText").textContent = data.task_id ? `task_id: ${data.task_id}` : "";
  $("#diResponse").textContent = pretty(data);
  renderDirectInspectTable(result.scopes || [], result.download_failures || []);
  const normalized = status.toLowerCase();
  $("#diStartBtn").disabled = normalized === "running";
  $("#diPauseBtn").disabled = normalized !== "running";
  $("#diResumeBtn").disabled = normalized !== "paused";
  if (normalized === "failed" || normalized === "completed") {
    $("#diStartBtn").disabled = false;
    $("#diPauseBtn").disabled = true;
    $("#diResumeBtn").disabled = true;
  }
}

function stopDirectInspectPolling() {
  if (state.directInspectPollTimer) clearInterval(state.directInspectPollTimer);
  state.directInspectPollTimer = null;
  state.directInspectPollingInFlight = false;
  state.directInspectPollFailureCount = 0;
}

async function fetchDirectInspectStatus() {
  if (state.directInspectPollingInFlight) return;
  state.directInspectPollingInFlight = true;
  if (!state.directInspectTaskId) return;
  try {
    const result = await frontendFetch(`/frontend-api/direct-inspect/status?task_id=${encodeURIComponent(state.directInspectTaskId)}`, { timeoutMs: 45000 });
    if (result.code !== 0) throw new Error(result.err_details || result.msg || "query failed");
    state.directInspectPollFailureCount = 0;
    const taskData = result.data || {};
    updateDirectInspectView(taskData);
    if (["completed", "failed"].includes(String(taskData.status || "").toLowerCase())) {
      stopDirectInspectPolling();
      showToast(String(taskData.status || "").toLowerCase() === "completed" ? "直接巡检完成" : `直接巡检失败：${taskData.error || ""}`);
    }
  } finally {
    state.directInspectPollingInFlight = false;
  }
}

function handleDirectInspectPollError(error) {
  state.directInspectPollFailureCount += 1;
  const status = String($("#diTaskStatus").textContent || "").trim().toLowerCase();
  const failCount = state.directInspectPollFailureCount;
  if (status === "running" && failCount >= 3) {
    stopDirectInspectPolling();
    setStatus($("#diTaskStatus"), "failed");
    $("#diTaskText").textContent = `巡检状态连续查询失败（${failCount}次），任务状态未知：${error.message}`;
    $("#diStartBtn").disabled = false;
    $("#diPauseBtn").disabled = true;
    $("#diResumeBtn").disabled = true;
    showToast(`巡检状态连续查询失败（${failCount}次）：${error.message}`);
    return;
  }
  showToast(`巡检状态查询失败（第${failCount}次）：${error.message}`);
}

function startDirectInspectPolling() {
  stopDirectInspectPolling();
  fetchDirectInspectStatus().catch((error) => {
    handleDirectInspectPollError(error);
  });
  state.directInspectPollTimer = setInterval(() => {
    fetchDirectInspectStatus().catch((error) => {
      handleDirectInspectPollError(error);
    });
  }, 3000);
}

async function startDirectInspectTask() {
  const currentStatus = String($("#diTaskStatus").textContent || "").trim().toLowerCase();
  const canResume = Boolean(state.directInspectTaskId) && ["paused", "failed"].includes(currentStatus);
  const envKey = $("#diEnvSelect").value;
  const scopeIds = parseScopeIdsFromText($("#diScopeInput").value);
  const timeoutMs = Math.max(10000, Number($("#diTimeoutInput").value || 300) * 1000);
  const concurrency = Math.max(1, Math.min(32, Number($("#diConcurrencyInput").value || 4)));
  const payload = canResume
    ? { resumeTaskId: state.directInspectTaskId }
    : {
        envKey,
        scopeIds,
        timeoutMs,
        concurrency,
        industryCheck: {
          enabled: $("#diIndustryCheckToggle").checked,
          model: $("#diModelInput").value.trim(),
          prompt: $("#diPromptInput").value,
        },
      };

  $("#diStartBtn").disabled = true;
  $("#diPauseBtn").disabled = false;
  $("#diResumeBtn").disabled = true;
  state.directInspectPollFailureCount = 0;
  $("#diTaskText").textContent = canResume ? "正在从断点继续巡检..." : "正在启动任务...";
  $("#diResponse").textContent = pretty({ status: "starting", request: payload });
  if (!canResume) {
    $("#diScopeTable").innerHTML = `<tr><td colspan="5">任务启动中...</td></tr>`;
  }

  try {
    const result = await frontendFetch("/frontend-api/direct-inspect/start", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
      timeoutMs: 15000,
    });
    if (result.code !== 0) throw new Error(result.err_details || result.msg || "start failed");
    state.directInspectTaskId = String(result.data?.task_id || "");
    updateDirectInspectView(result.data || {});
    startDirectInspectPolling();
    saveHistory({ type: canResume ? "direct_inspect_resume" : "direct_inspect_start", request: payload, response: result });
    showToast(canResume ? "已从断点继续巡检" : "直接巡检任务已启动");
  } catch (error) {
    $("#diTaskText").textContent = `启动失败：${error.message}`;
    $("#diResponse").textContent = error.stack || error.message;
    $("#diStartBtn").disabled = false;
    $("#diPauseBtn").disabled = true;
    $("#diResumeBtn").disabled = true;
    showToast(`启动失败：${error.message}`);
  }
}

async function controlDirectInspect(action) {
  if (!state.directInspectTaskId) {
    showToast("没有可控制的巡检任务");
    return;
  }
  const payload = {
    taskId: state.directInspectTaskId,
    action,
  };
  try {
    const result = await frontendFetch("/frontend-api/direct-inspect/control", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
      timeoutMs: 10000,
    });
    if (result.code !== 0) throw new Error(result.err_details || result.msg || "control failed");
    updateDirectInspectView(result.data || {});
    if (action === "pause") {
      $("#diPauseBtn").disabled = true;
      $("#diResumeBtn").disabled = false;
      $("#diStartBtn").disabled = false;
      showToast("已请求暂停，当前并发批次完成后会停下");
    } else {
      $("#diPauseBtn").disabled = false;
      $("#diResumeBtn").disabled = true;
      $("#diStartBtn").disabled = true;
      startDirectInspectPolling();
      showToast("任务已继续执行");
    }
  } catch (error) {
    showToast(`${action === "pause" ? "暂停" : "继续"}失败：${error.message}`);
  }
}

function summarizeV2Client(scopes) {
  return {
    scopes_with_value: scopes.filter((item) => item.has_value).length,
    scopes_without_value: scopes.filter((item) => !item.has_value).length,
    industry_mismatched_scopes: scopes.filter((item) => item.industry_check?.checked && !item.industry_check?.error && !item.industry_check?.matched).length,
  };
}

function renderV2Result(data) {
  const requestedCount = (data.requested_scope_ids || []).length;
  const downloadedCount = (data.downloaded_scope_ids || []).length;
  const scopes = data.scopes || [];
  const hasValue = Number(data.scopes_with_value || scopes.filter((item) => item.has_value).length || 0);
  const missing = Number(data.scopes_without_value || scopes.filter((item) => !item.has_value).length || 0);
  const industryMismatch = Number(
    data.industry_mismatched_scopes ||
      scopes.filter((item) => item.industry_check?.checked && !item.industry_check?.error && !item.industry_check?.matched).length ||
      0
  );
  const failures = data.download_failures || [];
  state.v2Scopes = scopes;
  state.v2DownloadFailures = failures;
  syncV2SelectedScopeIds();

  $("#v2RequestedMetric").textContent = String(requestedCount || scopes.length);
  $("#v2DownloadedMetric").textContent = String(downloadedCount || (data.full_download ? "全量" : 0));
  $("#v2HasValueMetric").textContent = String(hasValue);
  $("#v2MissingMetric").textContent = String(missing);
  $("#v2IndustryMismatchMetric").textContent = String(industryMismatch);
  $("#v2TaskText").textContent =
    failures.length > 0
      ? `完成，但有 ${failures.length} 个 scope 下载失败`
      : data.update_summary
        ? "巡检与回补完成"
        : scopes.length
          ? "下载与巡检完成"
          : "下载完成";
  $("#v2LocalPath").textContent = data.local_directory ? `本地目录：${data.local_directory}` : "";
  $("#v2Response").textContent = pretty(data);
  renderV2Table(scopes, failures);
}

async function readNdjson(response, onEvent) {
  if (!response.body) throw new Error("当前浏览器不支持流式响应");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() || "";
    for (const line of lines) {
      const text = line.trim();
      if (!text) continue;
      onEvent(JSON.parse(text));
    }
  }
  buffer += decoder.decode();
  const text = buffer.trim();
  if (text) onEvent(JSON.parse(text));
}

async function frontendStreamFetch(path, payload, timeoutMs, onEvent) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(path, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (!response.ok) {
      const text = await response.text();
      throw new Error(text || response.statusText);
    }
    await readNdjson(response, onEvent);
  } catch (error) {
    if (error.name === "AbortError") {
      throw new Error(`请求超时（${Math.round(timeoutMs / 1000)}秒）`);
    }
    throw error;
  } finally {
    clearTimeout(timeout);
  }
}

async function runV2Task(operation, activeButton, runningText, options = {}) {
  const scopeIds = parseV2ScopeIds();
  const timeoutSeconds = Math.max(10, Number($("#v2TimeoutInput").value || 300));
  const selectedScopeIds =
    Array.isArray(options.selectedScopeIds) && options.selectedScopeIds.length
      ? options.selectedScopeIds.map((item) => String(item || "").trim()).filter(Boolean)
      : [];
  if (options.forceIndustryCheck) $("#v2IndustryCheckToggle").checked = true;
  const payload = {
    envKey: $("#v2EnvSelect").value,
    operation,
    scopeIds,
    selectedScopeIds,
    timeoutMs: timeoutSeconds * 1000,
    industryCheck: {
      enabled: Boolean(options.forceIndustryCheck || $("#v2IndustryCheckToggle").checked),
      model: $("#v2IndustryModelInput").value.trim(),
      prompt: $("#v2IndustryPromptInput").value,
    },
  };
  const liveData = {
    requested_scope_ids: scopeIds,
    downloaded_scope_ids: [],
    download_failures: [],
    scopes: [],
    operation,
  };

  setV2ButtonsBusy(true, activeButton);
  setStatus($("#v2TaskStatus"), "running");
  $("#v2TaskText").textContent = runningText;
  $("#v2LocalPath").textContent = "";
  $("#v2Response").textContent = pretty({ status: "running", request: payload });
  $("#v2RequestedMetric").textContent = String(scopeIds.length || "全量");
  $("#v2DownloadedMetric").textContent = "0";
  $("#v2HasValueMetric").textContent = "0";
  $("#v2MissingMetric").textContent = "0";
  $("#v2IndustryMismatchMetric").textContent = "0";
  $("#v2ScopeTable").innerHTML = `<tr><td colspan="6">正在执行，请稍候...</td></tr>`;
  showToast(runningText);

  try {
    let finalData = null;
    let streamError = null;
    await frontendStreamFetch("/frontend-api/v2-cache-task-stream", payload, timeoutSeconds * 1000 + 10000, (event) => {
      if (event.type === "start") {
        Object.assign(liveData, event.data || {});
        $("#v2LocalPath").textContent = liveData.local_directory ? `本地目录：${liveData.local_directory}` : "";
      } else if (event.type === "progress") {
        $("#v2TaskText").textContent = event.message || runningText;
      } else if (event.type === "downloaded") {
        liveData.downloaded_scope_ids = event.downloaded_scope_ids || liveData.downloaded_scope_ids;
        $("#v2DownloadedMetric").textContent = String(liveData.downloaded_scope_ids.length);
        $("#v2TaskText").textContent = event.refreshed ? `已刷新 ${event.scope_id}` : `已下载 ${event.scope_id}`;
      } else if (event.type === "downloaded_full") {
        $("#v2DownloadedMetric").textContent = "全量";
        $("#v2TaskText").textContent = "全量下载完成，准备巡检";
      } else if (event.type === "download_failed") {
        liveData.download_failures.push(event.failure);
        state.v2DownloadFailures = liveData.download_failures;
        renderV2Table(liveData.scopes, liveData.download_failures);
      } else if (event.type === "scope") {
        const nextScope = event.scope;
        const index = liveData.scopes.findIndex((item) => item.scope_id === nextScope.scope_id);
        if (index >= 0) liveData.scopes[index] = nextScope;
        else liveData.scopes.push(nextScope);
        state.v2Scopes = liveData.scopes;
        syncV2SelectedScopeIds();
        const summary = event.summary || summarizeV2Client(liveData.scopes);
        $("#v2HasValueMetric").textContent = String(summary.scopes_with_value || 0);
        $("#v2MissingMetric").textContent = String(summary.scopes_without_value || 0);
        $("#v2IndustryMismatchMetric").textContent = String(summary.industry_mismatched_scopes || 0);
        $("#v2TaskText").textContent = `已巡检 ${liveData.scopes.length} 个 scope`;
        renderV2Table(liveData.scopes, liveData.download_failures);
      } else if (event.type === "updated") {
        liveData.update_summary = event.update_summary;
        $("#v2TaskText").textContent = "回补完成，正在重新下载与复检";
      } else if (event.type === "local_fix_upload") {
        liveData.upload_results = liveData.upload_results || [];
        liveData.upload_results.push(event.result);
        const targetScope = liveData.scopes.find((item) => item.scope_id === event.result.scope_id);
        if (targetScope) targetScope.local_fix_upload = event.result;
        $("#v2TaskText").textContent = event.result.uploaded
          ? `已修正并上传 ${event.result.scope_id}`
          : `修正/上传跳过或失败：${event.result.scope_id}`;
        renderV2Table(liveData.scopes, liveData.download_failures);
      } else if (event.type === "local_fix_uploaded") {
        liveData.local_fix_summary = event.local_fix_summary;
        $("#v2TaskText").textContent = `本地修正 ${event.local_fix_summary?.fixed_count || 0} 个，上传 ${event.local_fix_summary?.uploaded_count || 0} 个`;
      } else if (event.type === "inspected") {
        const summary = event.summary || summarizeV2Client(liveData.scopes);
        $("#v2HasValueMetric").textContent = String(summary.scopes_with_value || 0);
        $("#v2MissingMetric").textContent = String(summary.scopes_without_value || 0);
        $("#v2IndustryMismatchMetric").textContent = String(summary.industry_mismatched_scopes || 0);
      } else if (event.type === "done") {
        finalData = event.data || liveData;
      } else if (event.type === "error") {
        finalData = event.data || liveData;
        streamError = new Error(event.error || "V2 task failed");
      }
      $("#v2Response").textContent = pretty(finalData || liveData);
    });
    if (streamError) throw streamError;
    const result = { code: 0, msg: "", err_details: "", data: finalData || liveData };
    setStatus($("#v2TaskStatus"), result.data?.download_failures?.length ? "finished" : "ok");
    renderV2Result(result.data || {});
    saveHistory({ type: `v2_${operation}`, request: payload, response: result });
    showToast("V2 任务执行完成");
  } catch (error) {
    setStatus($("#v2TaskStatus"), "error");
    $("#v2TaskText").textContent = `执行失败：${error.message}`;
    $("#v2Response").textContent = error.stack || error.message;
    $("#v2ScopeTable").innerHTML = `<tr><td colspan="6">执行失败：${escapeHtml(error.message)}</td></tr>`;
    showToast(`V2 任务失败：${error.message}`);
  } finally {
    setV2ButtonsBusy(false);
  }
}

function bindEvents() {
  $$(".nav-item").forEach((button) => button.addEventListener("click", () => switchPanel(button.dataset.panel)));

  envSelect.addEventListener("change", () => {
    if (envSelect.value !== "custom") syncApiBase(envSelect.value);
    apiBaseInput.disabled = envSelect.value !== "custom";
  });
  apiBaseInput.addEventListener("change", () => syncApiBase(apiBaseInput.value));
  $("#healthBtn").addEventListener("click", healthCheck);

  $$("[data-industry]").forEach((button) => {
    button.addEventListener("click", async () => {
      state.industry = button.dataset.industry;
      $$("[data-industry]").forEach((item) => item.classList.toggle("is-selected", item === button));
      showToast(`切换到 ${state.industry}`);
      await loadSamplePayload();
    });
  });

  $("#loadSampleBtn").addEventListener("click", loadSamplePayload);
  $("#formatPayloadBtn").addEventListener("click", () => {
    try {
      setPayload(parsePayloadEditor());
      showToast("JSON 已格式化");
    } catch (error) {
      showToast(`JSON 格式错误：${error.message}`);
    }
  });
  $("#constructBtn").addEventListener("click", constructCache);
  $("#pollBtn").addEventListener("click", () => pollJob().catch((error) => showToast(`查询失败：${error.message}`)));
  $("#useScopeBtn").addEventListener("click", () => {
    const scope = state.lastJob?.scope_id || $("#scopeValue").textContent;
    if (scope && scope !== "未提交") {
      $("#answerScopeInput").value = scope;
      scheduleScopeIndustryLookup(0);
      switchPanel("answer");
      updateMetrics();
    }
  });

  $$("[data-mode]").forEach((button) => {
    button.addEventListener("click", () => {
      state.mode = button.dataset.mode;
      $$("[data-mode]").forEach((item) => item.classList.toggle("is-selected", item === button));
      $("#chatHint").textContent =
        state.mode === "single"
          ? "单轮模式会发送 question。"
          : state.mode === "multi"
            ? "多轮模式会累积并发送 messages。"
            : "主动提问模式会发送 proactive_trigger_reason=manual_trigger。";
      updateMetrics();
    });
  });

  // 入参形式切换：表单填写 / 粘贴 JSON
  $$("[data-input-mode]").forEach((button) => {
    button.addEventListener("click", () => {
      state.inputMode = button.dataset.inputMode;
      $$("[data-input-mode]").forEach((item) => item.classList.toggle("is-selected", item === button));
      const isForm = state.inputMode === "form";
      $("#answerFormFields").hidden = !isForm;
      $("#answerJsonField").hidden = isForm;
    });
  });

  $("#resetMessagesBtn").addEventListener("click", () => {
    resetAnswerDebugPanel();
    addMessage("meta", "问答调试内容已清空");
  });
  $("#answerScopeInput").addEventListener("input", () => scheduleScopeIndustryLookup());
  $("#sendAnswerBtn").addEventListener("click", sendAnswer);
  $("#questionInput").addEventListener("keydown", (event) => {
    if (event.isComposing || event.key !== "Enter" || event.shiftKey) return;
    event.preventDefault();
    if (!$("#sendAnswerBtn").disabled) sendAnswer();
  });
  $("#qqBuildPromptBtn").addEventListener("click", buildQqPrompt);
  $("#qqSendModelBtn").addEventListener("click", sendQqPromptToModel);
  chatLog.addEventListener("click", (event) => {
    const target = event.target.closest(".message[data-history-id]");
    if (!target) return;
    showHistoryResponse(target.dataset.historyId);
  });
  $("#copyLastPayloadBtn").addEventListener("click", async () => {
    if (!state.lastPayload) {
      showToast("还没有最近请求");
      return;
    }
    await navigator.clipboard.writeText(pretty(state.lastPayload));
    showToast("最近请求已复制");
  });
  $("#clearHistoryBtn").addEventListener("click", () => {
    state.history = [];
    localStorage.removeItem("aiLiveRag.history");
    renderHistory();
  });
  $("#v2DownloadBtn").addEventListener("click", () => {
    runV2Task("download", $("#v2DownloadBtn"), "正在下载指定 scope...");
  });
  $("#v2DirectInspectBtn").addEventListener("click", () => {
    switchPanel("directInspect");
    showToast("已进入直接巡检工作台");
  });
  $("#v2InspectBtn").addEventListener("click", () => {
    runV2Task("download-inspect", $("#v2InspectBtn"), "正在下载并巡检...");
  });
  $("#v2UpdateBtn").addEventListener("click", () => {
    runV2Task("download-inspect-update", $("#v2UpdateBtn"), "正在巡检并回补...");
  });
  $("#v2LocalUploadBtn").addEventListener("click", () => {
    const selectedScopeIds = [...state.v2SelectedUploadScopeIds];
    if (!selectedScopeIds.length) {
      showToast("请先勾选要上传的巡检项");
      return;
    }
    runV2Task("local-upload", $("#v2LocalUploadBtn"), `正在上传已选中的 ${selectedScopeIds.length} 项...`, {
      forceIndustryCheck: true,
      selectedScopeIds,
    });
  });
  $("#v2SelectAllFixableBtn").addEventListener("click", () => {
    state.v2SelectedUploadScopeIds = getV2FixableScopeIds();
    renderV2Table(state.v2Scopes, state.v2DownloadFailures);
  });
  $("#v2ClearSelectionBtn").addEventListener("click", () => {
    state.v2SelectedUploadScopeIds = [];
    renderV2Table(state.v2Scopes, state.v2DownloadFailures);
  });
  $("#v2ScopeTable").addEventListener("change", (event) => {
    const checkbox = event.target.closest(".v2-scope-checkbox");
    if (!checkbox) return;
    const scopeId = String(checkbox.dataset.scopeId || "").trim();
    if (!scopeId) return;
    if (checkbox.checked) {
      if (!state.v2SelectedUploadScopeIds.includes(scopeId)) state.v2SelectedUploadScopeIds.push(scopeId);
    } else {
      state.v2SelectedUploadScopeIds = state.v2SelectedUploadScopeIds.filter((item) => item !== scopeId);
    }
    updateV2SelectionSummary();
  });
  $("#v2ExportBtn").addEventListener("click", () => {
    if (!state.v2Scopes.length && !state.v2DownloadFailures.length) {
      showToast("暂无可导出的巡检结果");
      return;
    }
    exportScopesToExcel("v2_inspection_result", "v2", state.v2Scopes, state.v2DownloadFailures);
    showToast("V2巡检结果已导出");
  });
  $("#v2ClearBtn").addEventListener("click", resetV2Panel);
  $("#cwSourcePresetSelect").addEventListener("change", () => {
    const selectedKey = $("#cwSourcePresetSelect").value;
    const preset = state.cacheWorkbench.presets.find((item) => item.key === selectedKey);
    if (preset) {
      state.cacheWorkbench.sourceDir = preset.directory;
      $("#cwSourcePathInput").value = preset.directory;
      saveCacheWorkbenchPrefs();
    }
    syncCacheWorkbenchSourcePreset();
  });
  $("#cwSourcePathInput").addEventListener("input", () => {
    state.cacheWorkbench.sourceDir = $("#cwSourcePathInput").value.trim();
    saveCacheWorkbenchPrefs();
    syncCacheWorkbenchSourcePreset();
  });
  $("#cwConstructApiInput").addEventListener("change", () => {
    state.cacheWorkbench.constructApiBase = $("#cwConstructApiInput").value.trim();
    saveCacheWorkbenchPrefs();
  });
  $("#cwStartInput").addEventListener("change", applyCacheWorkbenchFilters);
  $("#cwEndInput").addEventListener("change", applyCacheWorkbenchFilters);
  $("#cwMissingFileSelect").addEventListener("change", () => {
    state.cacheWorkbench.missingFileKey = $("#cwMissingFileSelect").value;
    saveCacheWorkbenchPrefs();
    applyCacheWorkbenchFilters();
  });
  $("#cwOnlyMissingFileCheckbox").addEventListener("change", () => {
    state.cacheWorkbench.onlyMissingFile = $("#cwOnlyMissingFileCheckbox").checked;
    saveCacheWorkbenchPrefs();
    applyCacheWorkbenchFilters();
  });
  $("#cwScanBtn").addEventListener("click", () => {
    scanCacheWorkbenchSource($("#cwScanBtn"));
  });
  $("#cwDownloadBtn").addEventListener("click", () => {
    runCacheWorkbenchTask("download", $("#cwDownloadBtn"), "正在下载指定 scope...");
  });
  $("#cwExtractBtn").addEventListener("click", () => {
    runCacheWorkbenchTask("extract", $("#cwExtractBtn"), "正在解压已下载 tar 包...");
  });
  $("#cwRebuildBtn").addEventListener("click", () => {
    runCacheWorkbenchTask("rebuild", $("#cwRebuildBtn"), "正在重头构建缓存...");
  });
  $("#cwUploadBtn").addEventListener("click", () => {
    runCacheWorkbenchTask("upload", $("#cwUploadBtn"), "正在上传已选目录...");
  });
  $("#cwSelectVisibleBtn").addEventListener("click", () => {
    state.cacheWorkbench.selectedScopeIds = uniqueScopeIds(state.cacheWorkbench.filteredRecords.map((item) => item.scope_id));
    renderCacheWorkbenchTable();
  });
  $("#cwSelectAllCheckbox").addEventListener("change", (event) => {
    const visibleScopeIds = uniqueScopeIds(state.cacheWorkbench.filteredRecords.map((item) => item.scope_id));
    if (!visibleScopeIds.length) return;
    if (event.target.checked) {
      state.cacheWorkbench.selectedScopeIds = uniqueScopeIds([...state.cacheWorkbench.selectedScopeIds, ...visibleScopeIds]);
    } else {
      const visibleScopeIdSet = new Set(visibleScopeIds);
      state.cacheWorkbench.selectedScopeIds = state.cacheWorkbench.selectedScopeIds.filter((scopeId) => !visibleScopeIdSet.has(scopeId));
    }
    renderCacheWorkbenchTable();
  });
  $("#cwSelectFailedBtn").addEventListener("click", () => {
    const failedScopeIds = uniqueScopeIds((state.cacheWorkbench.failures || []).map((item) => item.scope_id));
    if (!failedScopeIds.length) {
      showToast("最近没有失败项");
      return;
    }
    $("#cwScopeInput").value = failedScopeIds.join("\n");
    const visibleScopeIds = new Set(state.cacheWorkbench.records.map((item) => item.scope_id));
    state.cacheWorkbench.selectedScopeIds = failedScopeIds.filter((scopeId) => visibleScopeIds.has(scopeId));
    renderCacheWorkbenchTable();
    showToast("已把失败 scope_id 回填到输入框");
  });
  $("#cwClearSelectionBtn").addEventListener("click", () => {
    state.cacheWorkbench.selectedScopeIds = [];
    renderCacheWorkbenchTable();
  });
  $("#cwExportFilteredBtn").addEventListener("click", exportCacheWorkbenchFilteredRecords);
  $("#cwExportFailuresBtn").addEventListener("click", () => {
    const failures = Array.isArray(state.cacheWorkbench.failures) ? state.cacheWorkbench.failures : [];
    if (!failures.length) {
      showToast("暂无失败项可导出");
      return;
    }
    const rows = [
      ["scope_id", "operation", "error", "source_directory", "recorded_at"],
      ...failures.map((item) => [
        String(item.scope_id || ""),
        String(item.operation || ""),
        String(item.error || ""),
        String(item.source_directory || ""),
        String(item.recorded_at || ""),
      ]),
    ];
    downloadCsvAsExcel("cache_workbench_failures", rows);
    showToast("失败列表已导出");
  });
  $("#cwScopeTable").addEventListener("change", (event) => {
    const checkbox = event.target.closest(".cw-scope-checkbox");
    if (!checkbox) return;
    const scopeId = String(checkbox.dataset.scopeId || "").trim();
    if (!scopeId) return;
    if (checkbox.checked) {
      state.cacheWorkbench.selectedScopeIds = uniqueScopeIds([...state.cacheWorkbench.selectedScopeIds, scopeId]);
    } else {
      state.cacheWorkbench.selectedScopeIds = state.cacheWorkbench.selectedScopeIds.filter((item) => item !== scopeId);
    }
    updateCacheWorkbenchSelectionSummary();
  });
  $("#diStartBtn").addEventListener("click", startDirectInspectTask);
  $("#diPauseBtn").addEventListener("click", () => controlDirectInspect("pause"));
  $("#diResumeBtn").addEventListener("click", () => controlDirectInspect("resume"));
  $("#diExportBtn").addEventListener("click", () => {
    let scopes = [];
    let failures = [];
    try {
      const raw = JSON.parse($("#diResponse").textContent || "{}");
      const result = raw.result || {};
      scopes = Array.isArray(result.scopes) ? result.scopes : [];
      failures = Array.isArray(result.download_failures) ? result.download_failures : [];
    } catch {
      scopes = [];
      failures = [];
    }
    if (!scopes.length && !failures.length) {
      showToast("暂无可导出的巡检结果");
      return;
    }
    exportScopesToExcel("direct_inspection_result", "direct_inspect", scopes, failures);
    showToast("直接巡检结果已导出");
  });
}

async function bootstrap() {
  try {
    const config = await frontendFetch("/frontend-api/config", { timeoutMs: 10000 });
    if (!localStorage.getItem("aiLiveRag.apiBase")) state.apiBase = config.defaultApiBase || state.apiBase;
  } catch {
    // The static UI still works with the default local target.
  }

  await loadUnifiedModelOptions();
  try {
    await loadCacheWorkbenchConfig();
  } catch (error) {
    console.warn("[cache-workbench] config load failed:", error);
    renderCacheWorkbenchFailureBox();
    updateCacheWorkbenchMetrics();
  }
  syncApiBase(state.apiBase);
  envSelect.value = [...envSelect.options].some((option) => option.value === state.apiBase) ? state.apiBase : "custom";
  apiBaseInput.disabled = envSelect.value !== "custom";
  bindEvents();
  $("#diPauseBtn").disabled = true;
  $("#diResumeBtn").disabled = true;
  setCacheWorkbenchProgress(0, 0, "待命");
  renderHistory();
  addMessage("meta", "准备就绪。先填写 scope_id，或到构建缓存页提交一个新任务。");
  await loadSamplePayload();
  updateMetrics();
}

bootstrap();
