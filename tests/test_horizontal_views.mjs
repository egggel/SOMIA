import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

// Exercise the actual editor transforms without starting a browser or changing annotations.
function definition(source, name) {
  const start = source.indexOf('function ' + name + '(');
  assert.ok(start >= 0, name);
  const brace = source.indexOf('{', start);
  let depth = 1, end = brace + 1;
  for (; depth; end++) {
    if (source[end] === '{') depth++;
    if (source[end] === '}') depth--;
  }
  return source.slice(start, end);
}
const fakeImageData = class {
  constructor(width, height) {
    Object.assign(this, {width, height, data: new Uint8ClampedArray(width*height*4)});
  }
};
for (const shape of [[40, 120], [120, 40]]) {
  for (const editor of ['soma', 'region']) {
    test(`${editor} editor preserves native clicks, shape ${shape}`, () => {
      const source = readFileSync(new URL(`../calibration_lab/${editor}_editor/app.js`, import.meta.url), 'utf8');
      const crop = {x: 8, y: 11, width: 24, height: 18};
      const context = vm.createContext({meta: {shape_yx: shape}, W: 700, H: 430,
        zoom: 1.7, pan: [13, -21], crop: () => crop, viewRect: () => crop,
        canvas: {getBoundingClientRect: () => ({left: 37, top: 29})}});
      const inverse = editor === 'soma' ? 'point' : 'native';
      vm.runInContext(['viewXY', 'transform', 'screen', inverse].map(name => definition(source, name)).join('\n'), context);
      const original = [19.25, 21.75];
      const [x, y] = editor === 'soma' ? context.screen(original) : context.screen(...original);
      const result = context[inverse]({clientX: x+37, clientY: y+29});
      const restored = editor === 'soma' ? result : [result.x, result.y];
      restored.forEach((value, i) => assert.ok(Math.abs(value-original[i]) < 1e-10));
    });
  }
  test(`image pixels and masks share the horizontal display transform, shape ${shape}`, () => {
    const [h, w] = shape;
    const raw = Uint16Array.from({length: h*w}, (_, i) => i % 255);
    const soma = readFileSync(new URL('../calibration_lab/soma_editor/app.js', import.meta.url), 'utf8');
    const context = vm.createContext({meta: {shape_yx: shape}, raw, black: 0, white: 255, ImageData: fakeImageData});
    vm.runInContext(['viewXY', 'imageData'].map(name => definition(soma, name)).join('\n'), context);
    const pixels = context.imageData({x: 0, y: 0, width: w, height: h});
    assert.ok(pixels.width >= pixels.height);
    const x = 17, y = 25;
    const [u, v] = context.viewXY(x, y);
    assert.equal(pixels.data[(v*pixels.width+u)*4], raw[y*w+x]);
    const union = new Uint8Array(h*w);
    union[y*w+x] = 1;
    let mask;
    Object.assign(context, {union, selectedMask: union, $: () => ({checked: false}),
      maskCanvas: {getContext: () => ({putImageData: data => {mask = data;}})},
      selectedCanvas: {getContext: () => ({putImageData() {}})}});
    const region = readFileSync(new URL('../calibration_lab/region_editor/app.js', import.meta.url), 'utf8');
    vm.runInContext(['edge', 'buildMaskImages'].map(name => definition(region, name)).join('\n'), context);
    context.buildMaskImages();
    assert.equal(mask.width, pixels.width);
    assert.equal(mask.data[(v*mask.width+u)*4+3], 255);
    assert.equal(mask.data.filter((value, i) => i%4 === 3 && value).length, 1);
  });
}
