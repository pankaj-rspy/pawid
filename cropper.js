// Lets people frame the animal with a square. Cropping improves matching.
const GREY = "rgb(124,124,124)";
const MAX = 1024;

export class Cropper {
  constructor(root) {
    this.root = root;
    this.canvas = root.querySelector("canvas");
    this.size = root.querySelector("input[type=range]");
    this.size.addEventListener("input", () => this.draw());
    this.canvas.addEventListener("pointerdown", (e) => {
      this.canvas.setPointerCapture(e.pointerId);
      this.moveTo(e);
    });
    this.canvas.addEventListener("pointermove", (e) => e.buttons && this.moveTo(e));
    this.canvas.addEventListener("keydown", (e) => {
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!d || !this.img) return;
      e.preventDefault();
      this.x += d[0] * this.img.width * 0.03;
      this.y += d[1] * this.img.height * 0.03;
      this.draw();
    });
  }

  async open(file) {
    const bmp = await createImageBitmap(file, { imageOrientation: "from-image" });
    const k = Math.min(1, MAX / Math.max(bmp.width, bmp.height));
    this.img = document.createElement("canvas");
    this.img.width = Math.max(1, Math.round(bmp.width * k));
    this.img.height = Math.max(1, Math.round(bmp.height * k));
    this.img.getContext("2d").drawImage(bmp, 0, 0, this.img.width, this.img.height);
    bmp.close();
    this.canvas.width = this.img.width;
    this.canvas.height = this.img.height;
    [this.x, this.y] = [this.img.width / 2, this.img.height / 2];
    this.size.value = 100;
    this.root.hidden = false;
    this.draw();
  }

  close() {
    this.img = null;
    this.root.hidden = true;
  }

  moveTo(e) {
    const r = this.canvas.getBoundingClientRect();
    this.x = ((e.clientX - r.left) / r.width) * this.img.width;
    this.y = ((e.clientY - r.top) / r.height) * this.img.height;
    this.draw();
  }

  box() {
    const { width: w, height: h } = this.img;
    const s = (Math.max(w, h) * this.size.value) / 100;
    const clamp = (v, max) => (s >= max ? max / 2 : Math.min(Math.max(v, s / 2), max - s / 2));
    this.x = clamp(this.x, w);
    this.y = clamp(this.y, h);
    return [this.x - s / 2, this.y - s / 2, s];
  }

  draw() {
    if (!this.img) return;
    const [x, y, s] = this.box();
    const g = this.canvas.getContext("2d");
    const { width: w, height: h } = this.canvas;
    g.drawImage(this.img, 0, 0);
    g.fillStyle = "rgba(20,20,20,.6)";
    g.beginPath();
    g.rect(0, 0, w, h);
    g.rect(x, y, s, s);
    g.fill("evenodd");
    g.strokeStyle = "#ffd23f";
    g.lineWidth = Math.max(3, w / 160);
    g.strokeRect(x, y, s, s);
  }

  /** Square canvas of the chosen area, padded with the grey used in training. */
  result() {
    const [x, y, s] = this.box();
    const c = document.createElement("canvas");
    c.width = c.height = Math.max(1, Math.round(s));
    const g = c.getContext("2d");
    g.fillStyle = GREY;
    g.fillRect(0, 0, c.width, c.height);
    g.drawImage(this.img, -x, -y);
    return c;
  }
}
