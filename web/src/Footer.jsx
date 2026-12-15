import { For } from "solid-js";

const REPO = "https://github.com/JKc66/CircuitVision";

const PROJECT = [
  ["Project page", "https://jawadk.me/CircuitVision/"],
  ["Case study", "https://jawadk.me/work/circuitvision/"],
  ["README and code", REPO],
  ["Known limitations", `${REPO}/blob/main/docs/LIMITATIONS.md`],
  ["How it was tested", `${REPO}/blob/main/docs/FIXES.md`],
  ["Changelog", `${REPO}/blob/main/CHANGELOG.md`],
  ["Report a problem", `${REPO}/issues`],
];

const BUILT_WITH = [
  ["YOLOv11", "https://github.com/ultralytics/ultralytics"],
  ["SAM 2", "https://github.com/facebookresearch/sam2"],
  ["OpenCV", "https://opencv.org"],
  ["Gemini", "https://ai.google.dev/gemini-api"],
  ["ngspice", "https://ngspice.sourceforge.io"],
  ["CircuitJS1", "https://www.falstad.com/circuit/"],
];

const TEAM = [
  {
    name: "Jawad Khan",
    role: "pipeline and web app",
    avatar: "https://avatars.githubusercontent.com/u/137785809?v=4&s=112",
    links: [
      ["linkedin", "LinkedIn", "https://www.linkedin.com/in/jkc66/"],
      ["github", "GitHub", "https://github.com/JKc66"],
      ["web", "Website", "https://jawadk.me"],
    ],
  },
  {
    name: "Mahmoud Sameh",
    role: "models",
    avatar: "https://avatars.githubusercontent.com/u/82774404?v=4&s=112",
    links: [
      ["linkedin", "LinkedIn", "https://www.linkedin.com/in/mah-sam"],
      ["github", "GitHub", "https://github.com/mah-sam"],
      ["web", "Website", "https://mahmoud-sameh.me"],
    ],
  },
  {
    name: "Prof. Adel Abdennour",
    role: "supervisor",
    avatar: "/team/adel-abdennour.webp",
    links: [
      ["linkedin", "LinkedIn", "https://www.linkedin.com/in/adel-benabdennour-66055224b/"],
      ["web", "Faculty page", "https://iu.edu.sa/f-m400681-0"],
    ],
  },
];

const ICONS = {
  github: () => (
    <path fill="currentColor" d="M12 .5a11.5 11.5 0 0 0-3.64 22.41c.58.1.79-.25.79-.55v-2.1c-3.2.7-3.88-1.37-3.88-1.37-.53-1.33-1.28-1.69-1.28-1.69-1.05-.71.08-.7.08-.7 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.7 1.26 3.36.96.1-.75.4-1.26.73-1.55-2.55-.29-5.24-1.28-5.24-5.68 0-1.26.45-2.28 1.19-3.09-.12-.29-.52-1.46.11-3.05 0 0 .97-.31 3.17 1.18a10.9 10.9 0 0 1 5.76 0c2.2-1.49 3.16-1.18 3.16-1.18.63 1.59.24 2.76.12 3.05.74.81 1.18 1.83 1.18 3.09 0 4.41-2.69 5.38-5.25 5.67.41.36.78 1.06.78 2.14v3.04c0 .3.2.66.8.55A11.5 11.5 0 0 0 12 .5z" />
  ),
  linkedin: () => (
    <path fill="currentColor" d="M20.45 20.45h-3.56v-5.57c0-1.33-.02-3.04-1.85-3.04-1.85 0-2.14 1.45-2.14 2.94v5.67H9.35V9h3.41v1.56h.05c.48-.9 1.64-1.85 3.37-1.85 3.6 0 4.27 2.37 4.27 5.46v6.28zM5.34 7.43a2.06 2.06 0 1 1 0-4.13 2.06 2.06 0 0 1 0 4.13zM7.12 20.45H3.56V9h3.56v11.45zM22.22 0H1.77C.79 0 0 .77 0 1.73v20.54C0 23.22.79 24 1.77 24h20.45c.98 0 1.78-.78 1.78-1.73V1.73C24 .77 23.2 0 22.22 0z" />
  ),
  web: () => (
    <g fill="none" stroke="currentColor" stroke-width="1.8">
      <circle cx="12" cy="12" r="10" />
      <path d="M2 12h20M12 2c3 3 4 6.5 4 10s-1 7-4 10c-3-3-4-6.5-4-10s1-7 4-10z" />
    </g>
  ),
};

function LinkList(props) {
  return (
    <nav class="foot-col" aria-label={props.title}>
      <h2>{props.title}</h2>
      <ul>
        <For each={props.links}>
          {([label, href]) => <li><a href={href} target="_blank" rel="noopener">{label}</a></li>}
        </For>
      </ul>
    </nav>
  );
}

export default function Footer() {
  return (
    <footer class="footer">
      <div class="foot-main">
        <div class="foot-col foot-team">
          <h2>Team</h2>
          <ul>
            <For each={TEAM}>
              {(p) => (
                <li class="person">
                  <img class="person-avatar" src={p.avatar} alt="" width="38" height="38" loading="lazy" />
                  <span class="person-name">{p.name}<small>{p.role}</small></span>
                  <span class="person-links">
                    <For each={p.links}>
                      {([icon, label, href]) => (
                        <a href={href} target="_blank" rel="noopener" aria-label={`${p.name} on ${label}`} title={label}>
                          <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">{ICONS[icon]()}</svg>
                        </a>
                      )}
                    </For>
                  </span>
                </li>
              )}
            </For>
          </ul>
        </div>
        <LinkList title="Project" links={PROJECT} />
        <LinkList title="Built with" links={BUILT_WITH} />
      </div>
      <p class="foot-note">
        <span>A Senior Design Project, Electrical Engineering, Islamic University of Madinah, 2024–25. Open source under <a href={`${REPO}/blob/main/LICENSE`} target="_blank" rel="noopener">Apache 2.0</a>.</span>
        <span>Demo limits apply, so please be gentle.</span>
      </p>
    </footer>
  );
}
