// Two ways to do the work behind the page, with the same four calls:
// the Python app on this computer, or, when the page comes from a plain website, a worker in the browser.

export class Problem extends Error {}

const local = {
  async status() {
    const status = await (await ask("api/status")).json();
    const cpu = (status.cpu || "CPU").replace(/\((R|TM)\)/g, "").replace(/\s+/g, " ").trim();
    return { ...status, where: `chạy trên ${cpu}` };
  },
  retry: () => ask("api/retry", { method: "POST" }),
  async open(file, detail) {
    return (await ask(`api/photos?detail=${detail}`, { method: "POST", body: file })).json();
  },
  async again(photo, detail) {
    return (await ask(`api/photos/${photo.id}/again?detail=${detail}`, { method: "POST" })).json();
  },
  async picture(photo, view, options = {}, full = false) {
    const query = new URLSearchParams({ ...options, ...(full && { full: 1 }) });
    return (await ask(`api/photos/${photo.id}/${view}?${query}`)).blob();
  },
};

async function ask(url, options) {
  let reply;
  try {
    reply = await fetch(url, options);
  } catch {
    throw new Problem("App đã tắt. Mở lại run.bat, rồi tải lại trang này.");
  }
  if (!reply.ok) {
    const body = await reply.json().catch(() => ({}));
    throw new Problem(body.error || "App gặp lỗi ngoài dự kiến. Hãy thử lại.");
  }
  return reply;
}

function inBrowser() {
  const worker = new Worker(new URL("./engine.js", import.meta.url), { type: "module" });
  const waiting = new Map();
  let tickets = 0;
  let broken = "";
  worker.onmessage = ({ data: { ticket, result, problem } }) => {
    const { done, fail } = waiting.get(ticket);
    waiting.delete(ticket);
    problem ? fail(new Problem(problem)) : done(result);
  };
  worker.onerror = () => {
    broken = "Trình duyệt này quá cũ để chạy app. Hãy dùng Chrome, Edge hoặc Firefox bản mới.";
    for (const { fail } of waiting.values()) fail(new Problem(broken));
    waiting.clear();
  };
  const run = (job, input) =>
    new Promise((done, fail) => {
      if (broken) return fail(new Problem(broken));
      waiting.set(++tickets, { done, fail });
      worker.postMessage({ ticket: tickets, job, input });
    });
  return {
    async status() {
      const status = await run("status");
      return { ...status, model: "Depth Anything V2 Small", where: `chạy trong trình duyệt này, ${status.threads} luồng CPU` };
    },
    retry: () => run("retry"),
    open: (file, detail) => run("open", { file, detail }),
    again: (photo, detail) => run("again", { id: photo.id, detail }),
    picture: (photo, view, options = {}, full = false) => run("picture", { id: photo.id, view, options, full }),
  };
}

export async function connect() {
  const reply = await fetch("api/status").catch(() => null);
  const isApp = reply?.ok && reply.headers.get("content-type")?.includes("json");
  return isApp ? local : inBrowser();
}
