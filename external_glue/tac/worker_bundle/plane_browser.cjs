const fs = require("node:fs");

const { company, businessURL } = require("./plane_network.cjs");

const BROWSER_ROOT = "/tmp/research-tree-tools";
const { chromium } = require(BROWSER_ROOT + "/qa/node_modules/playwright");

async function main() {
    const {port, path, email, password, clicks = []} = JSON.parse(fs.readFileSync(0, "utf8"));
    const origin = "http://127.0.0.1:" + port;
    const browser = await chromium.launch({
        executablePath: BROWSER_ROOT + "/browsers/chromium-1194/chrome-linux/chrome",
        headless: true,
        args: ["--no-sandbox", "--disable-dev-shm-usage", "--disable-background-networking", "--disable-gpu", "--disable-software-rasterizer"],
    });
    try {
        const context = await browser.newContext({serviceWorkers: "block", viewport:{width:3200,height:880}});
        await context.route("**/*", async route => {
            if (new URL(route.request().url()).origin === origin) {
                await route.continue();
            } else {
                await route.abort();
            }
        });
        const csrf = await context.request.get(origin + "/auth/get-csrf-token/", {timeout:8000});
        if (csrf.status() !== 200) {
            throw Error("Could not initialize the original Plane browser session.");
        }
        const token = (await csrf.json()).csrf_token;
        const login = await context.request.post(origin + "/auth/sign-in/", {
            headers: {Referer: origin + "/", "X-CSRFToken": token},
            form: {email, password, csrfmiddlewaretoken: token},
            maxRedirects: 0,
            timeout: 9000,
        });
        if (login.status() !== 302 || !(await context.cookies()).some(cookie => cookie.name === "plane-session-id")) {
            throw Error("Official Plane browser login failed.");
        }
        const page = await context.newPage();
        const network = new Set();
        page.on("request", request => {
            const url = businessURL(request, origin);
            if (url && network.size < 120) network.add(url);
        });
        const ownAccountLoaded = page.waitForResponse(response =>
            response.url() === origin + "/api/users/me/" && response.status() === 200,
            {timeout:12000}).then(() => true, () => false);
        const navigation = await page.goto(origin + path, {waitUntil:"domcontentloaded", timeout:15000});
        const authenticated = await ownAccountLoaded;
        if (authenticated) {
            await page.waitForLoadState("networkidle", {timeout:11000}).catch(() => {});
        }
        let actionError;
        for (const label of clicks) {
            const controls = page.getByText(label, {exact:true}).filter({visible:true});
            try {
                await controls.first().click({timeout:2500});
                await page.waitForLoadState("networkidle",{timeout:2500}).catch(() => {});
            } catch {
                actionError = "Could not click visible text: " + label;
                break;
            }
        }
        const visibleControls = await page.locator('button,[role=button],[role=menuitem],[role=option],label,[aria-haspopup]').evaluateAll(elements => {
            const texts = [];
            for (const el of elements) {
                const box=el.getBoundingClientRect();
                if (!box.width || !box.height || getComputedStyle(el).visibility !== "visible" || box.right < 0 || box.left >= innerWidth || box.bottom < 0 || box.top >= innerHeight) continue;
                const label=(el.innerText || el.getAttribute("aria-label") || el.getAttribute("title") || "").trim();
                if(label && label.length<=100 && !texts.includes(label)) texts.push(label);
            }
            return texts.slice(0,80);
        });
        const screen = await page.locator("body").evaluate(body => {
            const lines = new Set();
            const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
            while(walker.nextNode() && lines.size < 180) {
                const node = walker.currentNode, label=node.textContent.trim();
                if(!label || label.length>130 || !node.parentElement) continue;
                const range=document.createRange();
                range.selectNodeContents(node);
                const box=range.getBoundingClientRect(), x=box.x+box.width/2, y=box.y+box.height/2;
                if(!box.width || !box.height || x<0 || y<0 || x>=innerWidth || y>=innerHeight) continue;
                const front=document.elementFromPoint(x,y);
                if(front && (node.parentElement.contains(front) || front.contains(node.parentElement))) lines.add(label);
            }
            return [...lines];
        });
        const final = new URL(page.url());
        const body = await page.locator("body").innerText({timeout:7500});
        const links = authenticated && final.origin === origin ? await page.locator("a[href]").evaluateAll(anchors => {
            const links = new Map();
            for (const anchor of anchors) {
                const url = new URL(anchor.href);
                const label = (anchor.innerText || anchor.getAttribute("aria-label") || "").trim().slice(0, 90);
                if (url.origin === location.origin && /^\/tac(?:\/[a-z0-9_-]+)*\/?$/i.test(url.pathname) && label) {
                    links.set(url.pathname, label);
                }
            }
            return [...links].slice(0, 50);
        }) : [];
        console.log(JSON.stringify({
            status: navigation.status(),
            authenticated: authenticated && final.origin === origin,
            rendered_path: final.pathname,
            links: links.map(([path, label]) => ({label, url:company + path})),
            network_get_urls: authenticated && final.origin === origin ? [...network] : [],
            visible_text: screen,
            visible_controls: visibleControls,
            action_error: actionError,
            title: await page.title(),
            page_text: body.trim().slice(0,2200),
        }));
    } finally {
        await browser.close();
    }
}

main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
});
