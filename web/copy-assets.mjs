// Copies static assets from the repo into web/public before a build.
import { copyFileSync, mkdirSync } from "node:fs";
mkdirSync("public/team", { recursive: true });
copyFileSync("../static/images/og.png", "public/og.png");
copyFileSync("../site/team/adel-abdennour.webp", "public/team/adel-abdennour.webp");
