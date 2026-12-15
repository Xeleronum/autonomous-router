// The rpc entrypoint of the plugin: the host turns the `rpc` feature flag on only when this file
// exists next to the server entry. The bridge itself is the shared contract module — this file only
// re-exports it under the entrypoint's name, so both jobs stay in one place.
export { ROUTER_RPC, type RouterRpc } from "./bridge.ts";
