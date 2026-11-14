//! Independent reference for the native resident tests: runs the original CommonQuantize kernel on a real native
//! hidden row and returns its Q8 bytes. Also owns the Drop of the test Alias buffer view.

use super::{Alias, CHUNK, Context, DeviceBuffer, FixedOperation, download, ffi};

// The original CommonQuantize kernel, independently invoked on a real native hidden row.
pub(super) fn native_hidden_q8(context: &Context<'_>, input: &DeviceBuffer<'_>) -> Vec<u8> {
    let q = context.allocate(720).unwrap();
    let mut status = context.allocate(4).unwrap();
    status.copy_from(&[0; 4]).unwrap();
    let guard = context.enter().unwrap();
    let k = context.fixed_kernel(FixedOperation::CommonQuantize).unwrap();
    guard.finish().unwrap();
    let mut args = ffi::Q8QuantizeArguments::new(input.handle.unwrap(), q.handle.unwrap(), status.handle.unwrap(), 640);
    let guard = context.enter().unwrap();
    let launch = context.driver.api.launch_q8_quantize(k.function, 3, &mut args);
    context.complete_launch(launch, args, guard).unwrap();
    assert_eq!(download(&status), [0; 4]);
    let result = download(&q);
    status.release().unwrap();
    q.release().unwrap();
    result
}
impl Drop for Alias<'_, '_> {
    fn drop(&mut self) {
        self.workspace.buffers[CHUNK].as_mut().unwrap().handle = self.saved;
    }
}
