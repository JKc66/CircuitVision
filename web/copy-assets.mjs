// Copies static assets from the repo's static images into web/public before a build.
import { copyFileSync, mkdirSync } from "node:fs";
mkdirSync("public", { recursive: true });
copyFileSync("../static/images/sdp_banner_black.png", "public/banner.png");
copyFileSync("../static/images/og.png", "public/og.png");
