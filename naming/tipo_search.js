// Batch text-similarity search on Taiwan TIPO's public trademark search system.
// usage: node tipo_search.js out.json NAME1 NAME2 ...
const { chromium } = require('playwright');
const fs = require('fs');
const CLASSES = ['009', '016', '018', '025', '028', '030', '035', '041'];
const API = 'https://cloud.tipo.gov.tw/S282/S282BV1/api/';
const sleep = ms => new Promise(r => setTimeout(r, ms));

(async () => {
  const [out, ...names] = process.argv.slice(2);
  const result = fs.existsSync(out) ? JSON.parse(fs.readFileSync(out)) : {};
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('https://cloud.tipo.gov.tw/S282/S282WV1/', { waitUntil: 'networkidle', timeout: 90000 }).catch(() => {});
  const post = (path, body) => page.evaluate(async ([url, body]) => {
    const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    return r.ok ? r.json() : { error: r.status };
  }, [API + path, body]);

  for (const name of names) {
    if (result[name]) continue;
    const found = await post('search/wordSearch', {
      tmarkDraft: name,
      records: [{ name: '商標文字', value: name, oper: '文字近似', logic: 'AND' }],
    });
    if (!found.docs) { console.log(name, 'search failed', JSON.stringify(found).slice(0, 200)); continue; }
    const wanted = found.docs.filter(d => (d.feature_a || []).some(f => CLASSES.includes(f.slice(1)) && f[0] === 'B'));
    const hits = [];
    for (let i = 0; i < wanted.length; i += 20) {
      const rows = await post('result/list', { docs: wanted.slice(i, i + 20).map(d => d.docid) });
      for (const r of Array.isArray(rows) ? rows : []) {
        hits.push({ name: r.tmark_name, latin: r.tmark_draft_e_text, kind: r.item_name, valid: r.idxvalid,
                    classes: r.goods_class_text, owner: r.name_c_text, no: r.appl_no });
      }
      await sleep(400);
    }
    result[name] = { total: found.docs.length, inClasses: wanted.length, hits };
    fs.writeFileSync(out, JSON.stringify(result));
    console.log(name, 'total', found.docs.length, 'in target classes', wanted.length);
    await sleep(1500);
  }
  await browser.close();
})();
