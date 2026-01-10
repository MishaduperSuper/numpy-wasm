import struct
import tkinter as tk
from tkinter import messagebox

try:
    import wasmtime
except ImportError:  # pragma: no cover
    wasmtime = None


def parse_vector(text):
    if not text.strip():
        return []
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def load_wasm(path="numpy_wasm.wasm"):
    if wasmtime is None:
        raise RuntimeError("wasmtime Python package is not installed.")
    engine = wasmtime.Engine()
    store = wasmtime.Store(engine)
    module = wasmtime.Module.from_file(engine, path)
    instance = wasmtime.Instance(store, module, [])
    exports = instance.exports(store)
    return store, exports


def write_f64(memory, store, ptr, values):
    data = struct.pack(f"<{len(values)}d", *values)
    memory.write(store, data, ptr)


def read_f64(memory, store, ptr, length):
    raw = memory.read(store, ptr, ptr + 8 * length)
    return list(struct.unpack(f"<{length}d", raw))


def compute(exports, store, a_vals, b_vals):
    memory = exports["memory"]
    alloc_f64 = exports["alloc_f64"]
    ndarray_from_raw = exports["ndarray_from_raw"]
    ndarray_add = exports["ndarray_add"]
    ndarray_mul = exports["ndarray_mul"]
    ndarray_dot = exports["ndarray_dot"]
    ndarray_data_ptr = exports["ndarray_data_ptr"]
    ndarray_len = exports["ndarray_len"]
    ndarray_free = exports["ndarray_free"]

    if len(a_vals) != len(b_vals):
        raise ValueError("Vectors must have the same length.")

    a_ptr = alloc_f64(store, len(a_vals))
    b_ptr = alloc_f64(store, len(b_vals))
    write_f64(memory, store, a_ptr, a_vals)
    write_f64(memory, store, b_ptr, b_vals)

    a_arr = ndarray_from_raw(store, a_ptr, len(a_vals))
    b_arr = ndarray_from_raw(store, b_ptr, len(b_vals))

    add_arr = ndarray_add(store, a_arr, b_arr)
    mul_arr = ndarray_mul(store, a_arr, b_arr)
    dot_val = ndarray_dot(store, a_arr, b_arr)

    add_ptr = ndarray_data_ptr(store, add_arr)
    mul_ptr = ndarray_data_ptr(store, mul_arr)
    out_len = ndarray_len(store, add_arr)

    add_vals = read_f64(memory, store, add_ptr, out_len)
    mul_vals = read_f64(memory, store, mul_ptr, out_len)

    ndarray_free(store, add_arr)
    ndarray_free(store, mul_arr)
    ndarray_free(store, a_arr)
    ndarray_free(store, b_arr)

    return add_vals, mul_vals, dot_val


def main():
    root = tk.Tk()
    root.title("NumPy WASM Demo (Python GUI)")

    tk.Label(root, text="Vector A (comma-separated)").pack(anchor="w")
    entry_a = tk.Entry(root, width=60)
    entry_a.insert(0, "1, 2, 3")
    entry_a.pack(fill="x")

    tk.Label(root, text="Vector B (comma-separated)").pack(anchor="w", pady=(8, 0))
    entry_b = tk.Entry(root, width=60)
    entry_b.insert(0, "4, 5, 6")
    entry_b.pack(fill="x")

    output = tk.Text(root, height=8, width=60)
    output.pack(pady=10)

    def on_run():
        output.delete("1.0", tk.END)
        try:
            store, exports = load_wasm()
            a_vals = parse_vector(entry_a.get())
            b_vals = parse_vector(entry_b.get())
            add_vals, mul_vals, dot_val = compute(exports, store, a_vals, b_vals)
            output.insert(tk.END, f"add: {add_vals}\n")
            output.insert(tk.END, f"mul: {mul_vals}\n")
            output.insert(tk.END, f"dot: {dot_val}\n")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Error", str(exc))

    tk.Button(root, text="Run", command=on_run).pack()

    root.mainloop()


if __name__ == "__main__":
    main()
