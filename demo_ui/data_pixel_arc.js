/*
 * Data Pixel Arc — ThreeUI PredictiveArcCanvas, variant "data-pixel" (source revision SHA-256 fa86582fc870).
 *
 * A line-for-line port of two React/TypeScript files to plain JavaScript so it runs inside the Gradio page:
 *   src/shaders/data-pixel-arc/dataPixelArcRenderer.ts  -> createDataPixelArcRenderer (unchanged logic)
 *   src/shaders/data-pixel-arc/DataPixelArcCanvas.tsx   -> mountDataPixelArc (same lifecycle as the useEffect:
 *       ResizeObserver, IntersectionObserver, visibilitychange, requestAnimationFrame, hue/saturation filter)
 * The only addition is a prefers-reduced-motion check in the mount wrapper, which then draws one still frame.
 */
(function () {
  "use strict";

  var DATA_PIXEL_ARC_DEFAULTS = {
    mode: "dark",
    speed: 1,
    pixelSize: 8,
    arcCenter: 0.4,
    arcDrop: 0.9,
    thickness: 0.35,
    brightness: 1,
    hue: 0,
    saturation: 1,
  };

  function resolveMode(mode) {
    if (mode === "light" || mode === 1 || mode === "1") return "light";
    return "dark";
  }

  function createDataPixelArcRenderer(canvas, getOptions) {
    var context = canvas.getContext("2d", { alpha: false });
    if (!context) return null;
    var width = 1;
    var height = 1;
    var time = 0;
    var lightBackground = null;
    var resize = function (nextWidth, nextHeight) {
      width = Math.max(1, nextWidth);
      height = Math.max(1, nextHeight);
      var pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.round(width * pixelRatio);
      canvas.height = Math.round(height * pixelRatio);
      context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      lightBackground = context.createLinearGradient(0, 0, 0, height);
      lightBackground.addColorStop(0, "#f8faf6");
      lightBackground.addColorStop(0.58, "#f3f6f1");
      lightBackground.addColorStop(1, "#edf1ec");
    };
    var render = function () {
      var options = getOptions();
      var isLight = resolveMode(options.mode) === "light";
      context.fillStyle = isLight && lightBackground ? lightBackground : "#030308";
      context.fillRect(0, 0, width, height);
      var cols = Math.ceil(width / options.pixelSize);
      var rows = Math.ceil(height / options.pixelSize);
      var arcCenterY = height * options.arcCenter;
      var arcDrop = height * options.arcDrop;
      var thickness = height * options.thickness;
      for (var x = 0; x < cols; x += 1) {
        for (var y = 0; y < rows; y += 1) {
          var px = x * options.pixelSize;
          var py = y * options.pixelSize;
          var nx = (px / width) * 2 - 1;
          var curveY = arcCenterY + Math.pow(Math.abs(nx), 1.8) * arcDrop;
          var intensity = Math.max(0, 1 - Math.abs(py - curveY) / thickness);
          if (intensity <= 0.01) continue;
          var wave1 = Math.sin(nx * 4 - time * 1.5) * 0.1;
          var wave2 = Math.cos(py * 0.01 + time) * 0.1;
          intensity = Math.max(0, Math.min(1, intensity + wave1 + wave2));
          intensity *= Math.max(0, 1 - Math.pow(Math.abs(nx), 2.5));
          if (intensity <= 0.02) continue;
          var coreStrength = Math.pow(intensity, 3);
          var middleStrength = Math.pow(intensity, 1.5);
          var r, g, b;
          if (isLight) {
            // Sage edge pixels hold their shape on paper while the emerald core stays vivid.
            var pigment = Math.pow(intensity, 0.78);
            var inkStrength = Math.max(0.45, Math.min(1.35, options.brightness));
            var paper = [238, 242, 237];
            var ink = [
              192 - 172 * pigment - 10 * coreStrength,
              204 - 88 * pigment + 18 * coreStrength,
              193 - 132 * pigment + 4 * coreStrength,
            ];
            r = Math.max(0, Math.min(255, Math.round(paper[0] + (ink[0] - paper[0]) * inkStrength)));
            g = Math.max(0, Math.min(255, Math.round(paper[1] + (ink[1] - paper[1]) * inkStrength)));
            b = Math.max(0, Math.min(255, Math.round(paper[2] + (ink[2] - paper[2]) * inkStrength)));
          } else {
            r = Math.floor((30 * intensity + 100 * coreStrength) * options.brightness);
            g = Math.floor((220 * middleStrength + 40 * coreStrength) * options.brightness);
            b = Math.floor((80 * intensity + 50 * coreStrength) * options.brightness);
          }
          context.fillStyle = "rgb(" + r + ", " + g + ", " + b + ")";
          context.globalAlpha = isLight ? Math.min(1, 0.22 + Math.pow(intensity, 0.68) * 0.78) : intensity;
          context.fillRect(px, py, options.pixelSize - 1, options.pixelSize - 1);
        }
      }
      context.globalAlpha = 1;
      time += 0.02 * options.speed;
    };
    return { resize: resize, render: render };
  }

  /* <DataPixelArcCanvas {...props} /> : builds the same host/canvas markup and runs the same effect. */
  function mountDataPixelArc(parent, props) {
    props = props || {};
    var className = props.className || "";
    var options = Object.assign({}, DATA_PIXEL_ARC_DEFAULTS, props);
    delete options.className;

    var host = document.createElement("div");
    host.className = "threeui-background data-pixel-arc data-pixel-arc--" + options.mode + (className ? " " + className : "");
    host.setAttribute("data-mode", options.mode);
    var canvas = document.createElement("canvas");
    canvas.style.filter = "hue-rotate(" + options.hue + "deg) saturate(" + options.saturation + ")";
    host.appendChild(canvas);
    parent.appendChild(host);

    var renderer = createDataPixelArcRenderer(canvas, function () { return options; });
    if (!renderer) return host;
    var reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var frame = 0;
    var visible = true;
    var resize = function () { var bounds = host.getBoundingClientRect(); renderer.resize(bounds.width, bounds.height); renderer.render(); };
    var tick = function () { renderer.render(); frame = visible && !document.hidden && !reduced ? requestAnimationFrame(tick) : 0; };
    var observer = new ResizeObserver(resize);
    var intersection = new IntersectionObserver(function (entries) {
      var entry = entries[0];
      visible = entry ? entry.isIntersecting : true;
      if (visible && !frame && !reduced) frame = requestAnimationFrame(tick);
      if (!visible && frame) { cancelAnimationFrame(frame); frame = 0; }
    });
    var visibility = function () {
      if (document.hidden && frame) { cancelAnimationFrame(frame); frame = 0; }
      else if (!document.hidden && visible && !frame && !reduced) frame = requestAnimationFrame(tick);
    };
    observer.observe(host); intersection.observe(host); document.addEventListener("visibilitychange", visibility); resize();
    if (!reduced) frame = requestAnimationFrame(tick);
    return host;
  }

  window.ThreeUIDataPixelArc = { mount: mountDataPixelArc, defaults: DATA_PIXEL_ARC_DEFAULTS };
})();
