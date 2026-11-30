/**
 * onnxruntime-web (bundled build) starts its WASM threads as Workers of the *current script*
 * (`new Worker(import.meta.url, { name: "em-pthread" })`). When the runtime is bundled into one
 * of our workers, every thread therefore re-runs that worker's module, and assigning
 * `self.onmessage` there replaces Emscripten's thread bootstrap handler: the threads never start
 * and the first multi-threaded inference hangs. App handlers must only be installed in the real
 * worker, never in an onnxruntime thread.
 */
export const isOrtThread = (): boolean => (self as { name?: string }).name?.startsWith("em-pthread") ?? false;
