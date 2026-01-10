let wasmInstance;
let wasmMemory;

async function loadWasm(path) {
  const wasmUrl = path
    ? new URL(path, import.meta.url)
    : new URL("./numpy_wasm.wasm", import.meta.url);
  const response = await fetch(wasmUrl);
  if (!response.ok) {
    throw new Error(`Failed to load WASM (${response.status} ${response.statusText}) at ${wasmUrl}`);
  }
  const bytes = await response.arrayBuffer();
  const { instance } = await WebAssembly.instantiate(bytes, {});
  wasmInstance = instance;
  wasmMemory = instance.exports.memory;
  return instance;
}

function ensureLoaded() {
  if (!wasmInstance) {
    throw new Error("WASM module not loaded. Call np.init() first.");
  }
}

export class NDArray {
  constructor(ptr) {
    this.ptr = ptr;
  }

  get length() {
    ensureLoaded();
    return wasmInstance.exports.ndarray_len(this.ptr);
  }

  get shape() {
    ensureLoaded();
    const ndim = wasmInstance.exports.ndarray_ndim(this.ptr);
    const shapePtr = wasmInstance.exports.ndarray_shape_ptr(this.ptr);
    const view = new Uint32Array(wasmMemory.buffer, shapePtr, ndim);
    return Array.from(view);
  }

  get strides() {
    ensureLoaded();
    const ndim = wasmInstance.exports.ndarray_ndim(this.ptr);
    const stridePtr = wasmInstance.exports.ndarray_strides_ptr(this.ptr);
    const view = new Uint32Array(wasmMemory.buffer, stridePtr, ndim);
    return Array.from(view);
  }

  toTypedArray() {
    ensureLoaded();
    const len = this.length;
    const dataPtr = wasmInstance.exports.ndarray_data_ptr(this.ptr);
    return new Float64Array(wasmMemory.buffer, dataPtr, len);
  }

  toString() {
    return `NDArray(${JSON.stringify(Array.from(this.toTypedArray()))}, shape=${JSON.stringify(this.shape)})`;
  }

  free() {
    ensureLoaded();
    wasmInstance.exports.ndarray_free(this.ptr);
    this.ptr = 0;
  }
}

export async function init(path) {
  await loadWasm(path);
  return exports;
}

export function array(values) {
  ensureLoaded();
  const len = values.length;
  const dataPtr = wasmInstance.exports.alloc_f64(len);
  const view = new Float64Array(wasmMemory.buffer, dataPtr, len);
  view.set(values);
  const arrayPtr = wasmInstance.exports.ndarray_from_raw(dataPtr, len);
  return new NDArray(arrayPtr);
}

export function zeros(len) {
  ensureLoaded();
  const ptr = wasmInstance.exports.ndarray_zeros(len);
  return new NDArray(ptr);
}

export function add(a, b) {
  ensureLoaded();
  const ptr = wasmInstance.exports.ndarray_add(a.ptr, b.ptr);
  if (!ptr) {
    throw new Error("add failed: shape mismatch");
  }
  return new NDArray(ptr);
}

export function mul(a, b) {
  ensureLoaded();
  const ptr = wasmInstance.exports.ndarray_mul(a.ptr, b.ptr);
  if (!ptr) {
    throw new Error("mul failed: shape mismatch");
  }
  return new NDArray(ptr);
}

export function dot(a, b) {
  ensureLoaded();
  return wasmInstance.exports.ndarray_dot(a.ptr, b.ptr);
}

export const exports = {
  init,
  NDArray,
  array,
  zeros,
  add,
  mul,
  dot,
};

export default exports;
