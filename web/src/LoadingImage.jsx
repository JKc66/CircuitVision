import { createEffect, createSignal, Show } from "solid-js";

/** An image that holds its space and shimmers until it has loaded. `size` is [width, height]. */
export default function LoadingImage(props) {
  const [state, setState] = createSignal("loading"); // loading | ready | failed
  createEffect(
    () => props.src,
    (_src, prev) => {
      if (prev !== undefined) setState("loading");
    }
  );

  return (
    <span
      class={`limg ${state()} ${props.class || ""}`}
      style={props.size ? { "aspect-ratio": `${props.size[0]} / ${props.size[1]}` } : undefined}
      aria-busy={state() === "loading"}
    >
      <img
        src={props.src}
        alt={props.alt}
        loading={props.eager ? "eager" : "lazy"}
        decoding="async"
        onLoad={() => setState("ready")}
        onError={() => setState("failed")}
      />
      <Show when={state() === "failed"}><span class="limg-msg">This image didn't load.</span></Show>
    </span>
  );
}
