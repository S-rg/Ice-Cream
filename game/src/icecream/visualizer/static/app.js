/**
 * Ice Cream Card Game Visualizer & Replay Engine
 */

// Rank mapping and scoring values
const RANK_NAMES = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"];
const RANK_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1];
const UNKNOWN = -1;
const EMPTY = -2;
const NONE_CARD = -3;

// Application State
const AppState = {
  mode: "live", // "live" | "replay"
  perspective: 0, // -1: God Mode, 0..N-1: Player perspective
  liveState: null,
  activeReplay: null,
  replayStep: 0,
  isPlaying: false,
  playTimer: null,
  autoBotPlaying: false,
  autoBotTimer: null,
  botSpeedMs: 400,
  replaySpeedMs: 400,
  currentInteractiveAction: null, // For multi-step selection if needed
};

// DOM Elements
const el = {
  tabLive: document.getElementById("tab-live"),
  tabReplay: document.getElementById("tab-replay"),
  perspectiveSelect: document.getElementById("perspective-select"),
  btnNewGame: document.getElementById("btn-new-game"),
  btnSaveGame: document.getElementById("btn-save-game"),
  btnReplaysMenu: document.getElementById("btn-replays-menu"),
  btnToggleLog: document.getElementById("btn-toggle-log"),

  // Table
  turnBadge: document.getElementById("turn-badge"),
  phaseBadge: document.getElementById("phase-badge"),
  actorBadge: document.getElementById("actor-badge"),
  seedBadge: document.getElementById("seed-badge"),
  stopAnnouncement: document.getElementById("stop-announcement"),
  stopCallerName: document.getElementById("stop-caller-name"),
  stopTurnsLeft: document.getElementById("stop-turns-left"),

  opponentsContainer: document.getElementById("opponents-container"),
  drawPile: document.getElementById("draw-pile"),
  deckCount: document.getElementById("deck-count"),
  drawnCard: document.getElementById("drawn-card"),
  discardCard: document.getElementById("discard-card"),
  discardCount: document.getElementById("discard-count"),

  player0Name: document.getElementById("player0-name"),
  player0ScoreBadge: document.getElementById("player0-score-badge"),
  player0ExpectedBadge: document.getElementById("player0-expected-badge"),
  playerTurnIndicator: document.getElementById("player-turn-indicator"),
  player0Grid: document.getElementById("player0-grid"),

  // Controls
  liveControlsBar: document.getElementById("live-controls-bar"),
  botControls: document.getElementById("bot-controls"),
  btnBotStep: document.getElementById("btn-bot-step"),
  btnBotAuto: document.getElementById("btn-bot-auto"),
  botSpeedInput: document.getElementById("bot-speed"),
  botSpeedVal: document.getElementById("bot-speed-val"),

  humanActions: document.getElementById("human-actions"),
  actionPrompt: document.getElementById("action-prompt"),
  actionButtonsList: document.getElementById("action-buttons-list"),

  // Replay
  replayControlsBar: document.getElementById("replay-controls-bar"),
  replayScrubber: document.getElementById("replay-scrubber"),
  curStep: document.getElementById("cur-step"),
  maxStep: document.getElementById("max-step"),
  btnScrubStart: document.getElementById("btn-scrub-start"),
  btnScrubPrev: document.getElementById("btn-scrub-prev"),
  btnScrubPlay: document.getElementById("btn-scrub-play"),
  btnScrubNext: document.getElementById("btn-scrub-next"),
  btnScrubEnd: document.getElementById("btn-scrub-end"),
  replaySpeedSelect: document.getElementById("replay-speed"),
  replayActionSummary: document.getElementById("replay-action-summary"),

  // Sidebar
  sidebar: document.getElementById("sidebar"),
  eventsLogList: document.getElementById("events-log-list"),
  btnClearLog: document.getElementById("btn-clear-log"),
  discardMatrix: document.getElementById("discard-matrix"),
  rulesInfoBox: document.getElementById("rules-info-box"),

  // Modals
  modalNewGame: document.getElementById("modal-new-game"),
  modalSavedGames: document.getElementById("modal-saved-games"),
  modalGameOver: document.getElementById("modal-game-over"),
  replaysTableBody: document.getElementById("replays-table-body"),
  replayFileInput: document.getElementById("replay-file-input"),
  btnStartGameSubmit: document.getElementById("btn-start-game-submit"),
  cfgPlayers: document.getElementById("cfg-players"),
  playerRows: document.getElementById("player-rows"),
  cfgSeed: document.getElementById("cfg-seed"),
  btnRandSeed: document.getElementById("btn-rand-seed"),
  winnerText: document.getElementById("winner-text"),
  finalScoresTable: document.getElementById("final-scores-table"),
  btnRematch: document.getElementById("btn-rematch"),
  btnSaveFromOver: document.getElementById("btn-save-from-over"),
};

// Initialize Application
document.addEventListener("DOMContentLoaded", () => {
  setupEventListeners();
  setupSidebarTabs();
  buildNewGamePlayerRows(2);
  buildDiscardMatrix();
  fetchInitialState();
  loadPlayerTypes().then(() => buildNewGamePlayerRows(parseInt(el.cfgPlayers.value, 10) || 2));
});

// Event Listeners
function setupEventListeners() {
  // Mode toggle
  el.tabLive.addEventListener("click", () => switchMode("live"));
  el.tabReplay.addEventListener("click", () => switchMode("replay"));

  // Perspective
  el.perspectiveSelect.addEventListener("change", (e) => {
    AppState.perspective = parseInt(e.target.value, 10);
    renderCurrentFrame();
  });

  // Header buttons
  el.btnNewGame.addEventListener("click", () => openModal(el.modalNewGame));
  el.btnSaveGame.addEventListener("click", saveCurrentLiveGame);
  el.btnReplaysMenu.addEventListener("click", openReplaysModal);
  el.btnToggleLog.addEventListener("click", () => {
    el.sidebar.classList.toggle("hidden");
  });

  // Modal close handlers
  document.querySelectorAll(".modal-close").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      const modal = e.target.closest(".modal");
      if (modal) closeModal(modal);
    });
  });

  // New game configuration
  el.cfgPlayers.addEventListener("change", (e) => {
    buildNewGamePlayerRows(parseInt(e.target.value, 10));
  });

  el.btnRandSeed.addEventListener("click", () => {
    el.cfgSeed.value = Math.floor(Math.random() * 90000) + 1000;
  });

  el.btnStartGameSubmit.addEventListener("click", startNewLiveGame);

  // Live controls
  el.btnBotStep.addEventListener("click", () => stepLiveAction(null));
  el.btnBotAuto.addEventListener("click", toggleBotAutoPlay);
  el.botSpeedInput.addEventListener("input", (e) => {
    AppState.botSpeedMs = parseInt(e.target.value, 10);
    el.botSpeedVal.textContent = (AppState.botSpeedMs / 1000).toFixed(1) + "s";
  });

  // Draw pile click
  el.drawPile.addEventListener("click", () => {
    if (AppState.mode !== "live") return;
    const drawAct = findActionByName("DRAW");
    if (drawAct) stepLiveAction(drawAct.action_id);
  });

  // Replay controls
  el.replayScrubber.addEventListener("input", (e) => {
    pauseReplay();
    setReplayStep(parseInt(e.target.value, 10));
  });
  el.btnScrubStart.addEventListener("click", () => {
    pauseReplay();
    setReplayStep(0);
  });
  el.btnScrubPrev.addEventListener("click", () => {
    pauseReplay();
    setReplayStep(AppState.replayStep - 1);
  });
  el.btnScrubPlay.addEventListener("click", toggleReplayPlay);
  el.btnScrubNext.addEventListener("click", () => {
    pauseReplay();
    setReplayStep(AppState.replayStep + 1);
  });
  el.btnScrubEnd.addEventListener("click", () => {
    pauseReplay();
    if (AppState.activeReplay) setReplayStep(AppState.activeReplay.frames.length - 1);
  });
  el.replaySpeedSelect.addEventListener("change", (e) => {
    AppState.replaySpeedMs = parseInt(e.target.value, 10);
    if (AppState.isPlaying) {
      pauseReplay();
      startReplayLoop();
    }
  });

  // Upload replay
  el.replayFileInput.addEventListener("change", handleReplayFileUpload);

  // Clear log
  el.btnClearLog.addEventListener("click", () => {
    el.eventsLogList.innerHTML = "";
  });

  // Game over modal buttons
  el.btnRematch.addEventListener("click", () => {
    closeModal(el.modalGameOver);
    openModal(el.modalNewGame);
  });
  el.btnSaveFromOver.addEventListener("click", () => {
    closeModal(el.modalGameOver);
    saveCurrentLiveGame();
  });
}

function setupSidebarTabs() {
  document.querySelectorAll(".side-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".side-tab").forEach((t) => t.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      tab.classList.add("active");
      const target = document.getElementById("tab-content-" + tab.dataset.tab);
      if (target) target.classList.add("active");
    });
  });
}

// Fetch Initial State from Server
async function fetchInitialState() {
  try {
    const res = await fetch("/api/live/state");
    const data = await res.json();
    if (data && data.session_active) {
      AppState.liveState = data;
      updatePerspectiveOptions(data.num_players, data.player_names);
      renderLiveGame();
    } else {
      // Start default 2-player live game
      await createDefaultLiveGame();
    }
  } catch (err) {
    console.error("Failed to fetch initial state:", err);
  }
}

async function createDefaultLiveGame() {
  const payload = {
    num_players: 2,
    max_slots: 4,
    powers_enabled: true,
    matching_enabled: true,
    stop_enabled: true,
    penalty_enabled: false,
    seed: Math.floor(Math.random() * 90000) + 1000,
    players: [
      { type: "human", name: "You" },
      { type: "heuristic", name: "Heuristic Bot" },
    ],
  };
  const res = await fetch("/api/live/new", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  AppState.liveState = data;
  updatePerspectiveOptions(data.num_players, data.player_names);
  renderLiveGame();
}

// Mode Switching
function switchMode(newMode) {
  AppState.mode = newMode;
  if (newMode === "live") {
    el.tabLive.classList.add("active");
    el.tabReplay.classList.remove("active");
    el.liveControlsBar.classList.remove("hidden");
    el.replayControlsBar.classList.add("hidden");
    pauseReplay();
    if (AppState.liveState) {
      updatePerspectiveOptions(AppState.liveState.num_players, AppState.liveState.player_names);
      renderLiveGame();
    }
  } else {
    el.tabLive.classList.remove("active");
    el.tabReplay.classList.add("active");
    el.liveControlsBar.classList.add("hidden");
    el.replayControlsBar.classList.remove("hidden");
    stopBotAutoPlay();
    if (AppState.activeReplay) {
      updatePerspectiveOptions(
        AppState.activeReplay.rules.num_players,
        AppState.activeReplay.player_names
      );
      renderReplay();
    } else {
      // Prompt open replays modal
      openReplaysModal();
    }
  }
}

// Update Perspective Selector Options
function updatePerspectiveOptions(numPlayers, playerNames) {
  const curVal = el.perspectiveSelect.value;
  el.perspectiveSelect.innerHTML = `<option value="-1">Omniscient (God Mode)</option>`;
  for (let i = 0; i < numPlayers; i++) {
    const name = (playerNames && playerNames[i]) || `Player ${i}`;
    el.perspectiveSelect.innerHTML += `<option value="${i}">${name}</option>`;
  }
  if (curVal !== "" && parseInt(curVal, 10) < numPlayers) {
    el.perspectiveSelect.value = curVal;
  } else {
    el.perspectiveSelect.value = "0";
  }
  AppState.perspective = parseInt(el.perspectiveSelect.value, 10);
}

// Rendering Core
function renderCurrentFrame() {
  if (AppState.mode === "live") {
    renderLiveGame();
  } else {
    renderReplay();
  }
}

function renderLiveGame() {
  const state = AppState.liveState;
  if (!state || !state.frame) return;
  const frame = state.frame;

  renderFrame(frame, state.num_players, state.player_names, state.player_types);

  // Status & seed
  el.seedBadge.textContent = `Seed: ${state.seed}`;

  // Human vs Bot controls
  if (state.is_terminal) {
    el.botControls.classList.add("hidden");
    el.humanActions.classList.remove("hidden");
    el.actionPrompt.textContent = "Game finished!";
    el.actionButtonsList.innerHTML = `<button class="btn btn-primary" onclick="openModal(el.modalGameOver)">🏆 View Game Results</button>`;
    stopBotAutoPlay();
  } else if (state.is_human_turn) {
    stopBotAutoPlay();
    el.botControls.classList.add("hidden");
    el.humanActions.classList.remove("hidden");
    renderHumanActionButtons(state.legal_actions);
  } else {
    el.humanActions.classList.add("hidden");
    el.botControls.classList.remove("hidden");
  }

  // Update discard matrix
  updateDiscardMatrix(frame.discard);

  // Check terminal modal
  if (state.is_terminal && !AppState.modalGameOverShown) {
    showGameOverModal(state.winner, state.scores, state.player_names);
  }
}

function renderReplay() {
  const replay = AppState.activeReplay;
  if (!replay || !replay.frames || replay.frames.length === 0) return;

  const frameIdx = Math.max(0, Math.min(AppState.replayStep, replay.frames.length - 1));
  const frame = replay.frames[frameIdx];

  renderFrame(frame, replay.rules.num_players, replay.player_names, replay.metadata.player_types);

  // Replay timeline indicators
  el.replayScrubber.max = replay.frames.length - 1;
  el.replayScrubber.value = frameIdx;
  el.curStep.textContent = frameIdx;
  el.maxStep.textContent = replay.frames.length - 1;

  // Replay action description
  let desc = `Step ${frame.step}: `;
  if (frame.action_name) {
    const actor = replay.player_names[frame.action_player] || `Player ${frame.action_player}`;
    const detailStr = frame.action_detail ? " " + JSON.stringify(frame.action_detail) : "";
    desc += `${actor} took ${frame.action_name}${detailStr}`;
  } else {
    desc += "Game Initial State";
  }
  if (frame.events && frame.events.length > 0) {
    const evMsgs = frame.events.map((e) => e.event_type).join(", ");
    desc += ` (Events: ${evMsgs})`;
  }
  el.replayActionSummary.textContent = desc;

  updateDiscardMatrix(frame.discard);
}

// Render a single ReplayFrame
function renderFrame(frame, numPlayers, playerNames, playerTypes) {
  // Header badges
  el.turnBadge.textContent = `Turn ${frame.turn}`;
  el.phaseBadge.textContent = frame.phase;
  const actorName = (playerNames && playerNames[frame.current_player]) || `Player ${frame.current_player}`;
  el.actorBadge.textContent = `${actorName} Acting`;

  // STOP banner
  if (frame.stop_caller !== null && frame.stop_caller !== undefined) {
    el.stopAnnouncement.classList.remove("hidden");
    el.stopCallerName.textContent = playerNames[frame.stop_caller] || `Player ${frame.stop_caller}`;
    el.stopTurnsLeft.textContent = frame.turns_left !== null ? frame.turns_left : 0;
  } else {
    el.stopAnnouncement.classList.add("hidden");
  }

  // Draw pile
  el.deckCount.textContent = frame.draw_pile_count;

  // Drawn card
  renderCardSlot(el.drawnCard, frame.drawn, false);

  // Discard pile top
  el.discardCount.textContent = frame.discard ? frame.discard.length : 0;
  renderCardSlot(el.discardCard, frame.discard_top, false);

  // Opponents vs Player 0
  renderOpponents(frame, numPlayers, playerNames);
  renderPlayer0Grid(frame);

  // Log events
  if (frame.events && frame.events.length > 0) {
    frame.events.forEach((ev) => appendLogEvent(ev, frame.step));
  }
}

// Render Opponent Seats
function renderOpponents(frame, numPlayers, playerNames) {
  el.opponentsContainer.innerHTML = "";
  const viewer = AppState.perspective;

  for (let p = 1; p < numPlayers; p++) {
    const cardEl = document.createElement("div");
    cardEl.className = "opponent-card";
    if (frame.current_player === p) cardEl.classList.add("acting");

    const pName = (playerNames && playerNames[p]) || `Player ${p}`;
    let scoreDisplay = "";
    if (viewer === -1) {
      scoreDisplay = `True: ${frame.scores[p]}`;
    } else {
      const exp = frame.expected_scores && frame.expected_scores[viewer] ? frame.expected_scores[viewer][p] : "?";
      scoreDisplay = `Exp: ${exp}`;
    }

    cardEl.innerHTML = `
      <div class="seat-header">
        <span class="seat-name">${pName}</span>
        <span class="seat-score">${scoreDisplay}</span>
      </div>
      <div class="cards-grid ${frame.grids[p].length > 4 ? "expanded" : ""}" id="opp-grid-${p}">
      </div>
    `;

    el.opponentsContainer.appendChild(cardEl);

    // Populate cards
    const gridEl = cardEl.querySelector(`#opp-grid-${p}`);
    const slotCount = frame.grids[p].length;
    for (let s = 0; s < slotCount; s++) {
      const slotWrap = document.createElement("div");
      slotWrap.className = "slot-wrapper";
      slotWrap.dataset.owner = p;
      slotWrap.dataset.slot = s;

      const cardDiv = document.createElement("div");
      const cardRank = getCardRankForViewer(frame, viewer, p, s);
      const isKnown = viewer === -1 || (frame.known && frame.known[viewer] && frame.known[viewer][p][s] !== UNKNOWN);
      renderCardElement(cardDiv, cardRank, isKnown, true);

      slotWrap.appendChild(cardDiv);
      const slotLbl = document.createElement("span");
      slotLbl.className = "slot-num";
      slotLbl.textContent = `#${s}`;
      slotWrap.appendChild(slotLbl);

      // Interactive click for opponent slot (e.g. Peek Opponent or Swap)
      slotWrap.addEventListener("click", () => handleSlotClick(p, s));

      gridEl.appendChild(slotWrap);
    }
  }
}

// Render Player 0 (Bottom main area)
function renderPlayer0Grid(frame) {
  const viewer = AppState.perspective;
  const p = 0;

  // Identity and scores
  if (viewer === -1) {
    el.player0ScoreBadge.textContent = `True Score: ${frame.scores[p]}`;
    el.player0ExpectedBadge.textContent = `Exp: ${frame.expected_scores && frame.expected_scores[0] ? frame.expected_scores[0][p] : 0}`;
  } else {
    const exp = frame.expected_scores && frame.expected_scores[viewer] ? frame.expected_scores[viewer][p] : "?";
    el.player0ScoreBadge.textContent = `Expected: ${exp}`;
    el.player0ExpectedBadge.textContent = viewer === p ? `(Your Perspective)` : `Seen by P${viewer}`;
  }

  // Active turn glow
  if (frame.current_player === p) {
    el.playerTurnIndicator.classList.remove("hidden");
    el.playerTurnIndicator.textContent = "YOUR TURN";
  } else {
    el.playerTurnIndicator.classList.add("hidden");
  }

  // Populate grid
  el.player0Grid.innerHTML = "";
  const slotCount = frame.grids[p].length;
  if (slotCount > 4) el.player0Grid.classList.add("expanded");
  else el.player0Grid.classList.remove("expanded");

  for (let s = 0; s < slotCount; s++) {
    const slotWrap = document.createElement("div");
    slotWrap.className = "slot-wrapper";
    slotWrap.dataset.owner = p;
    slotWrap.dataset.slot = s;

    // Check if interactive
    if (AppState.mode === "live" && AppState.liveState && AppState.liveState.is_human_turn) {
      if (isSlotInteractiveForAction(p, s)) {
        slotWrap.classList.add("interactive");
      }
    }

    const cardDiv = document.createElement("div");
    const cardRank = getCardRankForViewer(frame, viewer, p, s);
    const isKnown = viewer === -1 || (frame.known && frame.known[viewer] && frame.known[viewer][p][s] !== UNKNOWN);
    renderCardElement(cardDiv, cardRank, isKnown, false);

    slotWrap.appendChild(cardDiv);
    const slotLbl = document.createElement("span");
    slotLbl.className = "slot-num";
    slotLbl.textContent = `Slot ${s}`;
    slotWrap.appendChild(slotLbl);

    slotWrap.addEventListener("click", () => handleSlotClick(p, s));

    el.player0Grid.appendChild(slotWrap);
  }
}

// Card Rank Resolution based on Viewer Perspective
function getCardRankForViewer(frame, viewer, owner, slot) {
  if (viewer === -1) {
    // God mode: return ground truth card
    return frame.grids[owner][slot];
  }
  // Seat perspective: check known array
  const k = frame.known[viewer][owner][slot];
  return k;
}

// Render Card Element with Styling & Rank Badges
function renderCardElement(elCard, rank, isKnown, isMini = false) {
  elCard.className = isMini ? "card card-mini" : "card";

  if (rank === EMPTY) {
    elCard.classList.add("card-empty");
    elCard.innerHTML = `<span class="placeholder-text">Empty</span>`;
    return;
  }

  if (!isKnown || rank === UNKNOWN) {
    elCard.classList.add("card-back");
    elCard.innerHTML = `<div class="card-inner-pattern">🍦</div>`;
    return;
  }

  // Known card
  elCard.classList.add("card-face");
  const rankStr = RANK_NAMES[rank] || "?";
  const val = RANK_VALUES[rank];
  const valStr = val > 0 ? `+${val}` : `${val}`;

  if (rankStr === "K") elCard.classList.add("king");
  else if (rankStr === "Q") elCard.classList.add("queen");
  else if (rankStr === "J") elCard.classList.add("jack");
  else if (rankStr === "7" || rankStr === "8" || rankStr === "9" || rankStr === "10") {
    elCard.classList.add("power-peek");
  }

  let powerTag = "";
  if (rankStr === "K") powerTag = "KING";
  else if (rankStr === "Q") powerTag = "PEEK/SWAP";
  else if (rankStr === "J") powerTag = "BLIND SWAP";
  else if (rankStr === "7" || rankStr === "8") powerTag = "PEEK OWN";
  else if (rankStr === "9" || rankStr === "10") powerTag = "PEEK OPP";

  elCard.innerHTML = `
    <div class="card-corner">
      <span class="card-rank">${rankStr}</span>
      <span class="card-val">${valStr}</span>
    </div>
    <div class="card-center">${rankStr}</div>
    ${powerTag ? `<span class="card-power-tag">${powerTag}</span>` : ""}
  `;
}

function renderCardSlot(container, rank, isMini = false) {
  container.className = isMini ? "card card-mini" : "card";
  if (rank === NONE_CARD || rank === EMPTY || rank === null || rank === undefined) {
    container.className = "card card-empty";
    container.innerHTML = `<span class="placeholder-text">None</span>`;
    return;
  }
  renderCardElement(container, rank, true, isMini);
}

// Action Handlers for Human Player
function renderHumanActionButtons(legalActions) {
  el.actionButtonsList.innerHTML = "";
  if (!legalActions || legalActions.length === 0) {
    el.actionPrompt.textContent = "No legal actions.";
    return;
  }

  const phase = AppState.liveState.frame.phase;
  el.actionPrompt.textContent = getPhasePrompt(phase);

  legalActions.forEach((act) => {
    const btn = document.createElement("button");
    btn.className = getActionButtonClass(act.name);
    btn.innerHTML = formatActionLabel(act);
    btn.addEventListener("click", () => stepLiveAction(act.action_id));
    el.actionButtonsList.appendChild(btn);
  });
}

function getPhasePrompt(phase) {
  switch (phase) {
    case "TURN_START":
      return "Start your turn: Draw a card or Call STOP!";
    case "PLACE":
      return "You drew a card! Discard it, or choose a slot below to replace:";
    case "POWER_PEEK_OWN":
      return "Power activated (7/8): Select one of your slots to peek:";
    case "POWER_PEEK_OTHER":
      return "Power activated (9/10): Select an opponent's card to peek:";
    case "POWER_SWAP_BLIND":
      return "Power activated (Jack): Select a pair to swap blind:";
    case "POWER_Q_SELECT":
      return "Power activated (Queen): Select 1 of your cards and 1 opponent card:";
    case "POWER_Q_DECIDE":
      return "Queen power: Decide whether to SWAP or KEEP the cards:";
    case "REACT":
      return "Reaction window: Match the discarded card if you hold it, or PASS:";
    default:
      return "Choose an action:";
  }
}

function getActionButtonClass(name) {
  if (name === "DRAW") return "btn btn-primary";
  if (name === "STOP") return "btn btn-danger";
  if (name === "DISCARD") return "btn btn-secondary";
  if (name === "REPLACE") return "btn btn-primary";
  if (name.includes("PEEK")) return "btn btn-secondary";
  if (name.includes("SWAP")) return "btn btn-warning";
  if (name === "MATCH") return "btn btn-warning";
  if (name === "PASS") return "btn btn-outline";
  return "btn btn-secondary";
}

function formatActionLabel(act) {
  const d = act.detail || {};
  if (act.name === "DRAW") return "📥 Draw Card";
  if (act.name === "STOP") return "🚨 Call STOP";
  if (act.name === "DISCARD") return "🗑️ Discard";
  if (act.name === "REPLACE") return `🔄 Replace Slot ${d.slot}`;
  if (act.name === "PEEK_OWN") return `👁️ Peek Slot ${d.slot}`;
  if (act.name === "PEEK_OTHER") return `👁️ Peek Opp ${d.rel_opp + 1} Slot ${d.slot}`;
  if (act.name === "SWAP_PAIR") return `🔀 Swap (Own ${d.own_slot} ↔ Opp ${d.rel_opp + 1} Slot ${d.opp_slot})`;
  if (act.name === "Q_SWAP") return "🔀 Queen Swap Cards";
  if (act.name === "Q_KEEP") return "🛡️ Queen Keep Cards";
  if (act.name === "MATCH") return `⚡ Match Slot ${d.slot}`;
  if (act.name === "PASS") return "⏭️ Pass";
  return act.name;
}

function isSlotInteractiveForAction(owner, slot) {
  if (!AppState.liveState || !AppState.liveState.legal_actions) return false;
  const acts = AppState.liveState.legal_actions;
  if (owner === 0) {
    return acts.some(
      (a) =>
        (a.name === "REPLACE" && a.detail.slot === slot) ||
        (a.name === "PEEK_OWN" && a.detail.slot === slot) ||
        (a.name === "MATCH" && a.detail.slot === slot)
    );
  } else {
    return acts.some(
      (a) => a.name === "PEEK_OTHER" && a.detail.rel_opp === owner - 1 && a.detail.slot === slot
    );
  }
}

function handleSlotClick(owner, slot) {
  if (AppState.mode !== "live" || !AppState.liveState || !AppState.liveState.is_human_turn) return;
  const acts = AppState.liveState.legal_actions;

  // Check matching legal actions for this slot
  let matchAct = null;
  if (owner === 0) {
    matchAct = acts.find(
      (a) =>
        (a.name === "REPLACE" && a.detail.slot === slot) ||
        (a.name === "PEEK_OWN" && a.detail.slot === slot) ||
        (a.name === "MATCH" && a.detail.slot === slot)
    );
  } else {
    matchAct = acts.find(
      (a) => a.name === "PEEK_OTHER" && a.detail.rel_opp === owner - 1 && a.detail.slot === slot
    );
  }

  if (matchAct) {
    stepLiveAction(matchAct.action_id);
  }
}

function findActionByName(name) {
  if (!AppState.liveState || !AppState.liveState.legal_actions) return null;
  return AppState.liveState.legal_actions.find((a) => a.name === name);
}

// Live Play API Calls
async function stepLiveAction(actionId) {
  try {
    const res = await fetch("/api/live/step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: actionId }),
    });
    const data = await res.json();
    if (data.error) {
      alert(data.error);
      return;
    }
    AppState.liveState = data;
    renderLiveGame();
  } catch (err) {
    console.error("Step failed:", err);
  }
}

function toggleBotAutoPlay() {
  if (AppState.autoBotPlaying) {
    stopBotAutoPlay();
  } else {
    startBotAutoPlay();
  }
}

function startBotAutoPlay() {
  AppState.autoBotPlaying = true;
  el.btnBotAuto.textContent = "⏸ Pause Auto Play";
  el.btnBotAuto.classList.replace("btn-secondary", "btn-warning");

  const runBotStep = async () => {
    if (!AppState.autoBotPlaying || !AppState.liveState) return;
    if (AppState.liveState.is_terminal || AppState.liveState.is_human_turn) {
      stopBotAutoPlay();
      return;
    }
    await stepLiveAction(null);
    if (AppState.autoBotPlaying && !AppState.liveState.is_human_turn && !AppState.liveState.is_terminal) {
      AppState.autoBotTimer = setTimeout(runBotStep, AppState.botSpeedMs);
    }
  };

  runBotStep();
}

function stopBotAutoPlay() {
  AppState.autoBotPlaying = false;
  if (AppState.autoBotTimer) clearTimeout(AppState.autoBotTimer);
  el.btnBotAuto.textContent = "⚡ Auto Play Bots";
  el.btnBotAuto.classList.replace("btn-warning", "btn-secondary");
}

// Replay Playback
function setReplayStep(newStep) {
  if (!AppState.activeReplay) return;
  const max = AppState.activeReplay.frames.length - 1;
  AppState.replayStep = Math.max(0, Math.min(newStep, max));
  renderReplay();
  if (AppState.replayStep >= max && AppState.isPlaying) {
    pauseReplay();
  }
}

function toggleReplayPlay() {
  if (AppState.isPlaying) {
    pauseReplay();
  } else {
    startReplayLoop();
  }
}

function startReplayLoop() {
  if (!AppState.activeReplay) return;
  AppState.isPlaying = true;
  el.btnScrubPlay.textContent = "⏸ Pause";
  el.btnScrubPlay.classList.replace("btn-primary", "btn-warning");

  // If already at end, reset to start
  if (AppState.replayStep >= AppState.activeReplay.frames.length - 1) {
    setReplayStep(0);
  }

  const loop = () => {
    if (!AppState.isPlaying || !AppState.activeReplay) return;
    if (AppState.replayStep < AppState.activeReplay.frames.length - 1) {
      setReplayStep(AppState.replayStep + 1);
      AppState.playTimer = setTimeout(loop, AppState.replaySpeedMs);
    } else {
      pauseReplay();
    }
  };

  AppState.playTimer = setTimeout(loop, AppState.replaySpeedMs);
}

function pauseReplay() {
  AppState.isPlaying = false;
  if (AppState.playTimer) clearTimeout(AppState.playTimer);
  el.btnScrubPlay.textContent = "▶ Play";
  el.btnScrubPlay.classList.replace("btn-warning", "btn-primary");
}

// Replays Management
async function openReplaysModal() {
  openModal(el.modalSavedGames);
  try {
    const res = await fetch("/api/replays");
    const data = await res.json();
    renderReplaysTable(data.replays || []);
  } catch (err) {
    console.error("Failed to load replays list:", err);
  }
}

function renderReplaysTable(replays) {
  el.replaysTableBody.innerHTML = "";
  if (replays.length === 0) {
    el.replaysTableBody.innerHTML = `<tr><td colspan="5" class="text-center">No saved games found</td></tr>`;
    return;
  }

  replays.forEach((rep) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${rep.title}</strong><br><small class="text-muted">${rep.filename}</small></td>
      <td>${rep.num_players} Players</td>
      <td>${rep.winner_name || "N/A"}</td>
      <td>${rep.total_steps || 0}</td>
      <td>
        <button class="btn btn-tiny btn-primary" onclick="loadReplayFile('${rep.filename}')">Load Replay</button>
      </td>
    `;
    el.replaysTableBody.appendChild(tr);
  });
}

async function loadReplayFile(filename) {
  try {
    const res = await fetch(`/api/replay/${encodeURIComponent(filename)}`);
    const data = await res.json();
    if (data.error) {
      alert(data.error);
      return;
    }
    AppState.activeReplay = data;
    AppState.replayStep = 0;
    closeModal(el.modalSavedGames);
    switchMode("replay");
  } catch (err) {
    console.error("Failed to load replay:", err);
  }
}

async function handleReplayFileUpload(e) {
  const file = e.target.files[0];
  if (!file) return;
  try {
    const text = await file.text();
    const json = JSON.parse(text);
    const res = await fetch("/api/replay/upload", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(json),
    });
    const data = await res.json();
    if (data.error) {
      alert("Invalid replay file: " + data.error);
      return;
    }
    AppState.activeReplay = data;
    AppState.replayStep = 0;
    closeModal(el.modalSavedGames);
    switchMode("replay");
  } catch (err) {
    alert("Error reading file: " + err.message);
  }
}

async function saveCurrentLiveGame() {
  if (!AppState.liveState) {
    alert("No active live game to save!");
    return;
  }
  try {
    const res = await fetch("/api/replay/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const data = await res.json();
    if (data.error) {
      alert("Error saving: " + data.error);
    } else {
      alert(`Game saved successfully as: ${data.filename}!`);
    }
  } catch (err) {
    console.error("Save error:", err);
  }
}

// Start New Game Modal Logic
// Seat types offered by the server: human/heuristic/random plus any trained
// agents registered by the launcher (python -m icecream_rl.play).
let PLAYER_TYPE_OPTIONS = [
  { value: "human", label: "Human" },
  { value: "heuristic", label: "Heuristic Bot" },
  { value: "random", label: "Random Bot" },
];

async function loadPlayerTypes() {
  try {
    const res = await fetch("/api/player_types");
    const data = await res.json();
    if (Array.isArray(data.player_types) && data.player_types.length) {
      PLAYER_TYPE_OPTIONS = data.player_types;
    }
  } catch (err) {
    console.warn("Could not load player types; using built-ins.", err);
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text;
  return div.innerHTML;
}

function buildNewGamePlayerRows(count) {
  el.playerRows.innerHTML = "";
  for (let i = 0; i < count; i++) {
    const row = document.createElement("div");
    row.className = "player-config-row";
    const defaultType = i === 0 ? "human" : "heuristic";
    const options = PLAYER_TYPE_OPTIONS.map(
      (o) =>
        `<option value="${escapeHtml(o.value)}" ${o.value === defaultType ? "selected" : ""}>${escapeHtml(o.label)}</option>`
    ).join("");
    row.innerHTML = `
      <input type="text" class="player-name-input" value="${i === 0 ? "You" : `Bot ${i}`}">
      <select class="player-type-input">${options}</select>
    `;
    el.playerRows.appendChild(row);
  }
}

async function startNewLiveGame() {
  const numPlayers = parseInt(el.cfgPlayers.value, 10);
  const rows = el.playerRows.querySelectorAll(".player-config-row");
  const players = [];
  rows.forEach((r) => {
    const name = r.querySelector(".player-name-input").value.trim();
    const type = r.querySelector(".player-type-input").value;
    players.push({ name, type });
  });

  const powersEnabled = document.getElementById("cfg-powers").checked;
  const matchingEnabled = document.getElementById("cfg-matching").checked;
  const stopEnabled = document.getElementById("cfg-stop").checked;
  const penaltyEnabled = document.getElementById("cfg-penalty").checked;
  const seed = el.cfgSeed.value ? parseInt(el.cfgSeed.value, 10) : Math.floor(Math.random() * 90000) + 1000;

  const payload = {
    num_players: numPlayers,
    max_slots: penaltyEnabled ? 6 : 4,
    powers_enabled: powersEnabled,
    matching_enabled: matchingEnabled,
    stop_enabled: stopEnabled,
    penalty_enabled: penaltyEnabled,
    seed: seed,
    players: players,
    title: `Live Match (${numPlayers} Players)`,
  };

  try {
    const res = await fetch("/api/live/new", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      alert(`Could not start the game: ${data.error || res.statusText}`);
      return;
    }
    AppState.liveState = data;
    AppState.modalGameOverShown = false;
    updatePerspectiveOptions(data.num_players, data.player_names);
    closeModal(el.modalNewGame);
    switchMode("live");
  } catch (err) {
    console.error("Failed to start new game:", err);
  }
}

// Game Over Modal
function showGameOverModal(winner, scores, playerNames) {
  AppState.modalGameOverShown = true;
  const wName = (playerNames && playerNames[winner]) || `Player ${winner}`;
  el.winnerText.textContent = `${wName} Wins!`;

  el.finalScoresTable.innerHTML = "";
  scores.forEach((s, p) => {
    const name = (playerNames && playerNames[p]) || `Player ${p}`;
    const row = document.createElement("div");
    row.style.display = "flex";
    row.style.justifyContent = "space-between";
    row.style.padding = "4px 8px";
    row.style.background = p === winner ? "rgba(245, 158, 11, 0.2)" : "rgba(255,255,255,0.05)";
    row.style.borderRadius = "4px";
    row.innerHTML = `<span><strong>${name}</strong></span><span>${s} pts</span>`;
    el.finalScoresTable.appendChild(row);
  });

  openModal(el.modalGameOver);
}

// Discard Matrix
function buildDiscardMatrix() {
  el.discardMatrix.innerHTML = "";
  RANK_NAMES.forEach((r, idx) => {
    const item = document.createElement("div");
    item.className = "matrix-item";
    item.id = `matrix-rank-${idx}`;
    item.innerHTML = `
      <div class="matrix-rank">${r}</div>
      <div class="matrix-count">0 / 4</div>
    `;
    el.discardMatrix.appendChild(item);
  });
}

function updateDiscardMatrix(discardList) {
  const counts = new Array(13).fill(0);
  if (discardList) {
    discardList.forEach((r) => {
      if (r >= 0 && r < 13) counts[r]++;
    });
  }
  counts.forEach((c, idx) => {
    const item = document.getElementById(`matrix-rank-${idx}`);
    if (item) {
      const countEl = item.querySelector(".matrix-count");
      countEl.textContent = `${c} / 4`;
      if (c === 4) item.style.opacity = "0.3";
      else item.style.opacity = "1";
    }
  });
}

// Event Log Feed
function appendLogEvent(ev, step) {
  const item = document.createElement("div");
  item.className = "log-item event-item";

  let detail = "";
  if (ev.event_type === "discard") {
    detail = `discarded ${ev.rank_str || ev.rank}`;
  } else if (ev.event_type === "draw") {
    detail = `drew a card`;
  } else if (ev.event_type === "replace") {
    detail = `replaced slot ${ev.slot}`;
  } else if (ev.event_type === "peek") {
    detail = `peeked slot ${ev.slot}`;
  } else if (ev.event_type === "swap") {
    detail = `swapped cards with Player ${ev.target_player}`;
  } else if (ev.event_type === "stop_called") {
    detail = `called STOP!`;
  } else {
    detail = `${ev.event_type} ${ev.message || ""}`;
  }

  item.innerHTML = `
    <div class="log-item-header">
      <span>Player ${ev.player}</span>
      <span>Step ${step}</span>
    </div>
    <div>${detail}</div>
  `;

  el.eventsLogList.prepend(item);
}

// Modal Helpers
function openModal(modalEl) {
  modalEl.classList.remove("hidden");
}

function closeModal(modalEl) {
  modalEl.classList.add("hidden");
}
