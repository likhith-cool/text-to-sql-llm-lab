// Capture the actual provisioned local Grafana dashboard with Chromium CDP.
import {spawn} from 'node:child_process';
import {mkdir, writeFile} from 'node:fs/promises';
import {resolve} from 'node:path';

const grafana = 'http://127.0.0.1:3000';
const executable = process.env.LAB_CHROME || 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe';
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
const profile = resolve('.tools/grafana-browser');
await mkdir(profile, {recursive:true});
const browser=spawn(executable,['--headless','--disable-gpu','--disable-background-networking','--disable-sync','--no-first-run','--disable-default-apps','--remote-debugging-port=9239',`--user-data-dir=${profile}`,'--window-size=1760,3000','about:blank'],{windowsHide:true,stdio:'ignore'});
let socket;
try {
    process.loadEnvFile('.env');
    const login = await fetch(grafana+'/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({user:process.env.GRAFANA_ADMIN_USER,password:process.env.GRAFANA_ADMIN_PASSWORD})});
    if(!login.ok)throw new Error(`Grafana login failed: ${login.status}`);
    let pages;
    for(let i=0;i<40;i++){
        try{pages=await (await fetch('http://127.0.0.1:9239/json/list')).json();break;}catch{await delay(500);}
    }
    if(!pages)throw new Error('Chromium DevTools endpoint unavailable');
    socket=new WebSocket(pages.find(p=>p.type==='page').webSocketDebuggerUrl);
    await new Promise((resolve,reject)=>{socket.addEventListener('open',resolve,{once:true});socket.addEventListener('error',reject,{once:true});});
    let id=0;const pending=new Map();
    socket.addEventListener('message',event=>{const response=JSON.parse(event.data);const request=pending.get(response.id);if(request){pending.delete(response.id);response.error?request.reject(new Error(JSON.stringify(response.error))):request.resolve(response.result);}});
    const command=(method,params={})=>new Promise((resolve,reject)=>{const next=++id;pending.set(next,{resolve,reject});socket.send(JSON.stringify({id:next,method,params}));});
    await command('Network.enable');await command('Page.enable');
    for(const raw of login.headers.getSetCookie()){
        const pair=raw.split(';')[0],i=pair.indexOf('=');
        await command('Network.setCookie',{name:pair.slice(0,i),value:pair.slice(i+1),url:grafana});
    }
    await command('Page.navigate',{url:grafana+'/d/llm-serving-lab?orgId=1&from=now-30m&to=now&kiosk'});
    await delay(12000);
    const title=await command('Runtime.evaluate',{expression:'document.title + " " + location.pathname',returnByValue:true});
    if(!title.result.value.includes('llm-serving-lab'))throw new Error(`Dashboard navigation failed: ${title.result.value}`);
    const screenshot=await command('Page.captureScreenshot',{format:'png',captureBeyondViewport:false});
    await mkdir('results/observability',{recursive:true});
    await writeFile('results/observability/dashboard.png',Buffer.from(screenshot.data,'base64'));
} finally {socket?.close();browser.kill();}
