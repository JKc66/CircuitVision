// PM2 process file. From the repo root:
//   pm2 start ecosystem.config.js && pm2 save
//   pm2 restart ecosystem.config.js --update-env   # after changing this file
//
// Secrets stay in .env, which the app reads itself, so PM2 never stores them.
const path = require("path");

module.exports = {
  apps: [
    {
      name: "circuitvision",
      cwd: __dirname,
      script: path.join(__dirname, ".venv/bin/uvicorn"),
      args: "api.server:app --host 127.0.0.1 --port 8502",
      interpreter: "none",
      exec_mode: "fork", // one process: the models take about 2.6 GB
      autorestart: true,
      max_restarts: 10,
      min_uptime: "60s", // loading the models takes about 20 s
      restart_delay: 5000,
      kill_timeout: 10000, // let a running analysis finish
      env: {
        CV_TORCH_THREADS: "4", // set to your core count
        CV_IP_HEADER: "cf-connecting-ip,x-forwarded-for",
        NGSPICE_LIBRARY_PATH: "/usr/lib/libngspice.so",
        PYTHONUNBUFFERED: "1",
      },
    },
  ],
};
