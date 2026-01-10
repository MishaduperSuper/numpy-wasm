use std::mem;

#[repr(C)]
pub struct NdArray {
    data_ptr: *mut f64,
    len: usize,
    ndim: usize,
    shape_ptr: *mut usize,
    strides_ptr: *mut usize,
}

fn vec_into_raw<T>(mut data: Vec<T>) -> *mut T {
    let ptr = data.as_mut_ptr();
    mem::forget(data);
    ptr
}

#[no_mangle]
pub extern "C" fn alloc_f64(len: usize) -> *mut f64 {
    let data = vec![0.0f64; len];
    vec_into_raw(data)
}

#[no_mangle]
pub extern "C" fn dealloc_f64(ptr: *mut f64, len: usize) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let _ = Vec::from_raw_parts(ptr, len, len);
    }
}

#[no_mangle]
pub extern "C" fn ndarray_from_raw(data_ptr: *mut f64, len: usize) -> *mut NdArray {
    if data_ptr.is_null() {
        return std::ptr::null_mut();
    }

    let shape_ptr = vec_into_raw(vec![len]);
    let strides_ptr = vec_into_raw(vec![1usize]);
    let array = NdArray {
        data_ptr,
        len,
        ndim: 1,
        shape_ptr,
        strides_ptr,
    };
    Box::into_raw(Box::new(array))
}

#[no_mangle]
pub extern "C" fn ndarray_zeros(len: usize) -> *mut NdArray {
    let data_ptr = alloc_f64(len);
    ndarray_from_raw(data_ptr, len)
}

#[no_mangle]
pub extern "C" fn ndarray_free(array_ptr: *mut NdArray) {
    if array_ptr.is_null() {
        return;
    }
    unsafe {
        let array = Box::from_raw(array_ptr);
        if !array.data_ptr.is_null() {
            let _ = Vec::from_raw_parts(array.data_ptr, array.len, array.len);
        }
        if !array.shape_ptr.is_null() {
            let _ = Vec::from_raw_parts(array.shape_ptr, array.ndim, array.ndim);
        }
        if !array.strides_ptr.is_null() {
            let _ = Vec::from_raw_parts(array.strides_ptr, array.ndim, array.ndim);
        }
    }
}

#[no_mangle]
pub extern "C" fn ndarray_data_ptr(array_ptr: *const NdArray) -> *mut f64 {
    if array_ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { (*array_ptr).data_ptr }
}

#[no_mangle]
pub extern "C" fn ndarray_len(array_ptr: *const NdArray) -> usize {
    if array_ptr.is_null() {
        return 0;
    }
    unsafe { (*array_ptr).len }
}

#[no_mangle]
pub extern "C" fn ndarray_shape_ptr(array_ptr: *const NdArray) -> *mut usize {
    if array_ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { (*array_ptr).shape_ptr }
}

#[no_mangle]
pub extern "C" fn ndarray_strides_ptr(array_ptr: *const NdArray) -> *mut usize {
    if array_ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { (*array_ptr).strides_ptr }
}

#[no_mangle]
pub extern "C" fn ndarray_ndim(array_ptr: *const NdArray) -> usize {
    if array_ptr.is_null() {
        return 0;
    }
    unsafe { (*array_ptr).ndim }
}

#[no_mangle]
pub extern "C" fn ndarray_add(a_ptr: *const NdArray, b_ptr: *const NdArray) -> *mut NdArray {
    if a_ptr.is_null() || b_ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        let a = &*a_ptr;
        let b = &*b_ptr;
        if a.len != b.len {
            return std::ptr::null_mut();
        }
        let mut out = Vec::with_capacity(a.len);
        for i in 0..a.len {
            let a_val = *a.data_ptr.add(i);
            let b_val = *b.data_ptr.add(i);
            out.push(a_val + b_val);
        }
        let data_ptr = vec_into_raw(out);
        ndarray_from_raw(data_ptr, a.len)
    }
}

#[no_mangle]
pub extern "C" fn ndarray_mul(a_ptr: *const NdArray, b_ptr: *const NdArray) -> *mut NdArray {
    if a_ptr.is_null() || b_ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        let a = &*a_ptr;
        let b = &*b_ptr;
        if a.len != b.len {
            return std::ptr::null_mut();
        }
        let mut out = Vec::with_capacity(a.len);
        for i in 0..a.len {
            let a_val = *a.data_ptr.add(i);
            let b_val = *b.data_ptr.add(i);
            out.push(a_val * b_val);
        }
        let data_ptr = vec_into_raw(out);
        ndarray_from_raw(data_ptr, a.len)
    }
}

#[no_mangle]
pub extern "C" fn ndarray_dot(a_ptr: *const NdArray, b_ptr: *const NdArray) -> f64 {
    if a_ptr.is_null() || b_ptr.is_null() {
        return 0.0;
    }
    unsafe {
        let a = &*a_ptr;
        let b = &*b_ptr;
        if a.len != b.len {
            return 0.0;
        }
        let mut acc = 0.0;
        for i in 0..a.len {
            let a_val = *a.data_ptr.add(i);
            let b_val = *b.data_ptr.add(i);
            acc += a_val * b_val;
        }
        acc
    }
}

#[no_mangle]
pub extern "C" fn ndarray_copy(array_ptr: *const NdArray) -> *mut NdArray {
    if array_ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        let array = &*array_ptr;
        let mut out = Vec::with_capacity(array.len);
        for i in 0..array.len {
            out.push(*array.data_ptr.add(i));
        }
        let data_ptr = vec_into_raw(out);
        ndarray_from_raw(data_ptr, array.len)
    }
}
