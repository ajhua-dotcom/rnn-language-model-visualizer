// Draws the network: real units and weights, a small sample of each layer.
// An edge is weight * activation, so an edge only lights up when its source unit is active.
// Values glide towards each new token's activations, and settle on them exactly.

const POSITIVE = [51, 140, 237], NEGATIVE = [235, 98, 99], IDLE = [107, 118, 132];
const TEXT = "#e8ecf1", MUTED = "#9aa5b3", PAGE = "#0e1116", RAISED = "#171c24";
const RADIUS = 6.5, TOP = 52, BOTTOM = 34, LABEL_ROOM = 150;

// How long each layer takes to catch up, in ms. Later layers lag, so the signal flows left to right.
const LAG = { embedding: 55, previous: 55, hidden: 75, output: 95, mixed: 95, value: 115, attended: 135, options: 155, flow: 155 };
const SETTLED = 0.004;
const LEVELS = 64; // edges of equal strength are drawn together, which keeps each redraw cheap
const OPTIONS = 8, MAX_OPTIONS = 9; // a ninth is added when the picked token wasn't in the top 8
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

const rgba = ([r, g, b], alpha) => `rgba(${r},${g},${b},${alpha})`;
const count = (n) => n.toLocaleString("en-US");

export const percent = (p) => (p >= 0.9995 ? "100%" : p < 0.001 ? "<0.1%" : `${(p * 100).toFixed(1)}%`);

export class NetworkDiagram {
  constructor(canvas, description) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.description = description;
    this.frame = null;
    const { weights } = description;
    const zeros = (n) => new Float32Array(n);
    const make = () => ({
      embedding: zeros(weights.input[0].length),
      previous: zeros(weights.recurrent[0].length),
      hidden: zeros(weights.input.length),
      output: zeros(weights.output.length),
      mixed: zeros(weights.value[0].length),
      value: zeros(weights.value.length),
      attended: zeros(weights.attended.length),
      options: zeros(MAX_OPTIONS),
      flow: zeros(MAX_OPTIONS * weights.attended.length),
    });
    this.now = make(); // what is on screen
    this.goal = make(); // the latest token's values
    this.active = 0; // fades from the idle gray weights to live activations
    this.request = 0;
    new ResizeObserver(() => this.resize()).observe(canvas);
    document.fonts.ready.then(() => this.draw());
  }

  show(frame) {
    this.frame = frame;
    const { goal } = this;
    for (const name of ["embedding", "previous", "hidden", "output", "mixed", "value", "attended"]) {
      goal[name].set(frame[name]);
    }
    goal.options.fill(0);
    goal.flow.fill(0);
    frame.options.forEach(([, p], i) => (goal.options[i] = Math.sqrt(p))); // square root, so unlikely options still show
    frame.option_flow.forEach((row, i) => goal.flow.set(row, i * row.length));

    if (reducedMotion.matches) {
      this.advance(Infinity);
      this.draw();
    } else if (!this.request) {
      this.last = performance.now();
      this.request = requestAnimationFrame((time) => this.tick(time));
    }
  }

  tick(time) {
    const moving = this.advance(Math.max(time - this.last, 0));
    this.last = time;
    this.draw();
    this.request = moving ? requestAnimationFrame((next) => this.tick(next)) : 0;
  }

  // Moves every value part of the way to its goal. Based on elapsed time, so the speed is the same on any screen.
  advance(elapsed) {
    let moving = false;
    const step = (from, to, lag) => {
      if (Math.abs(to - from) < SETTLED || elapsed === Infinity) return to;
      moving = true;
      return from + (to - from) * (1 - Math.exp(-elapsed / lag));
    };
    for (const [name, lag] of Object.entries(LAG)) {
      const now = this.now[name], goal = this.goal[name];
      for (let i = 0; i < now.length; i++) now[i] = step(now[i], goal[i], lag);
    }
    this.active = step(this.active, 1, 150);
    return moving;
  }

  resize() {
    const { canvas } = this, ratio = devicePixelRatio || 1;
    canvas.width = Math.round(canvas.clientWidth * ratio);
    canvas.height = Math.round(canvas.clientHeight * ratio);
    this.context.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.draw();
  }

  column(x, n, top, bottom) {
    const gap = Math.min((bottom - top) / Math.max(n - 1, 1), 34);
    const start = (top + bottom - gap * (n - 1)) / 2;
    return Array.from({ length: n }, (_, i) => ({ x, y: start + gap * i }));
  }

  draw() {
    const { canvas, context: c, frame, now } = this;
    const { weights, sizes, vocabulary } = this.description;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width) return;
    c.clearRect(0, 0, width, height);

    const left = 52, right = width - LABEL_ROOM, bottom = height - BOTTOM;
    const x = (i) => left + ((right - left) * i) / 5;
    const middle = (TOP + bottom) / 2;
    const inputs = weights.input[0].length;
    const layers = {
      embedding: this.column(x(0), inputs, TOP, middle - 26),
      previous: this.column(x(0), inputs, middle + 26, bottom),
      hidden: this.column(x(1), weights.input.length, TOP, bottom),
      output: this.column(x(2), weights.output.length, TOP, bottom),
      value: this.column(x(3), weights.value.length, TOP, bottom),
      attended: this.column(x(4), weights.attended.length, TOP, bottom),
      options: this.column(x(5), OPTIONS, TOP, bottom),
    };
    const [first, second] = layers.options;
    if (frame?.options.length > OPTIONS) {
      layers.options.push({ x: first.x, y: first.y + (second.y - first.y) * OPTIONS });
    }

    this.edges(layers.embedding, layers.hidden, weights.input, now.embedding);
    this.edges(layers.previous, layers.hidden, weights.recurrent, now.previous);
    this.edges(layers.hidden, layers.output, weights.output, now.hidden);
    this.edges(layers.output, layers.value, weights.value, now.mixed);
    this.edges(layers.value, layers.attended, weights.attended, now.value);
    const sources = layers.attended.length;
    this.lines(layers.attended, layers.options, (t, s) => now.flow[t * sources + s], this.active);

    this.recurrence(layers.hidden[0].x, layers.previous[0].x, bottom);

    for (const name of ["embedding", "previous", "hidden", "output", "value", "attended"]) {
      layers[name].forEach((at, i) => this.node(at, now[name][i]));
    }
    // The options are the likeliest 8, plus the picked token if it wasn't one of them.
    layers.options.forEach((at, i) => {
      const [piece, p] = frame?.options[i] ?? ["", 0];
      const picked = frame?.picked === i;
      this.node(at, now.options[i], picked);
      if (!frame) return;
      c.textAlign = "left";
      c.textBaseline = "middle";
      c.font = `${picked ? 600 : 400} 13px "Plex Mono", monospace`;
      c.fillStyle = picked ? TEXT : MUTED;
      c.fillText(piece, at.x + 16, at.y, 76);
      c.textAlign = "right";
      c.fillText(percent(p), width - 2, at.y);
    });

    const shown = (n, total) => `${n} of ${count(total)}`;
    this.heading(x(0), 14, "Embedding", shown(inputs, sizes.embedding));
    this.heading(x(0), middle - 7, "Previous hidden", shown(inputs, sizes.hidden));
    this.heading(x(1), 14, "Hidden (ReLU)", shown(layers.hidden.length, sizes.hidden));
    this.heading(x(2), 14, "RNN output", shown(layers.output.length, sizes.output));
    this.heading(x(3), 14, "Attention", shown(layers.value.length, sizes.value));
    this.heading(x(4), 14, "Projection", shown(layers.attended.length, sizes.attended));
    this.heading(x(5), 14, "Softmax", shown(layers.options.length, vocabulary));
  }

  // rows[target][source], each already scaled so that a strong edge is about 1
  edges(from, to, rows, activations) {
    if (this.active < 1) this.lines(from, to, (t, s) => Math.abs(rows[t][s]) * 0.25, 1 - this.active, IDLE);
    if (this.active > 0) this.lines(from, to, (t, s) => rows[t][s] * activations[s], this.active);
  }

  lines(from, to, flowAt, opacity, color) {
    const c = this.context;
    const paths = new Map();
    for (let t = 0; t < to.length; t++) {
      for (let s = 0; s < from.length; s++) {
        const flow = flowAt(t, s), level = Math.round(Math.min(Math.abs(flow), 1) * LEVELS);
        if (level < 2) continue;
        const key = flow > 0 ? level : -level;
        let path = paths.get(key);
        if (!path) paths.set(key, (path = new Path2D()));
        path.moveTo(from[s].x, from[s].y);
        path.lineTo(to[t].x, to[t].y);
      }
    }
    for (const key of [...paths.keys()].sort((a, b) => Math.abs(a) - Math.abs(b))) {
      const strength = Math.abs(key) / LEVELS;
      c.strokeStyle = rgba(color ?? (key > 0 ? POSITIVE : NEGATIVE), strength * 0.85 * opacity);
      c.lineWidth = 0.5 + strength * 1.5;
      c.stroke(paths.get(key));
    }
  }

  node({ x, y }, value, picked = false) {
    const c = this.context;
    c.beginPath();
    c.arc(x, y, RADIUS, 0, Math.PI * 2);
    c.fillStyle = RAISED;
    c.fill();
    c.fillStyle = rgba(value < 0 ? NEGATIVE : POSITIVE, Math.min(Math.abs(value), 1));
    c.fill();
    c.strokeStyle = picked ? TEXT : rgba(IDLE, 1);
    c.lineWidth = picked ? 2 : 1;
    c.stroke();
  }

  // The hidden state is carried over to the next token.
  recurrence(fromX, toX, bottom) {
    const c = this.context, y = bottom + 10, drop = bottom + 24;
    c.strokeStyle = c.fillStyle = MUTED;
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(fromX, y);
    c.lineTo(fromX, drop);
    c.lineTo(toX, drop);
    c.lineTo(toX, y + 4);
    c.stroke();
    c.beginPath();
    c.moveTo(toX, y - 1);
    c.lineTo(toX - 4, y + 6);
    c.lineTo(toX + 4, y + 6);
    c.fill();
    this.label((fromX + toX) / 2, drop, "next token", `12px "Plex Sans", sans-serif`, MUTED);
  }

  heading(x, y, title, detail) {
    this.label(x, y, title, `600 13px "Plex Sans", sans-serif`, TEXT);
    this.label(x, y + 16, detail, `12px "Plex Sans", sans-serif`, MUTED);
  }

  label(x, y, text, font, color) {
    const c = this.context;
    c.font = font;
    c.textAlign = "center";
    c.textBaseline = "middle";
    const half = c.measureText(text).width / 2;
    x = Math.max(x, half);
    c.fillStyle = PAGE;
    c.fillRect(x - half - 4, y - 8, half * 2 + 8, 16);
    c.fillStyle = color;
    c.fillText(text, x, y);
  }
}
