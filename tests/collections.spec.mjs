import {test, expect} from '@playwright/test';
import fs from 'node:fs';
const manifest=JSON.parse(fs.readFileSync('tests/fixtures/collection-manifest.json','utf8'));
const baseline=JSON.parse(fs.readFileSync('tests/fixtures/continuous-reading-baseline.json','utf8'));
const url=(base,path)=>new URL(path,base).href;
for (const [id, count] of [['ddpm', 4], ['ddim', 5]]) {
  test(`${id} legacy URL redirects to its collection`, async ({page, baseURL}) => {
    await page.goto(url(baseURL, `posts/${id}-derivation/`));
    await expect(page).toHaveURL(url(baseURL, `collections/${id}/`));
    await expect(page.locator('.collection-episodes .episode-card')).toHaveCount(count);
  });
}
for(const width of [320,375,768,1440]){
  for(const item of manifest){
    const slug=item.target.split('/')[2];
    test(`${slug} preserves all math as continuous visible reading at ${width}px`,async({page,baseURL})=>{
      const errors=[];page.on('pageerror',e=>errors.push(e.message));
      await page.setViewportSize({width,height:900});
      await page.goto(url(baseURL,`posts/${slug}/`));
      await expect(page.locator('.collection-nav [aria-current="page"]')).toHaveCount(1);
      await expect(page.locator('.post-meta')).toContainText(slug.startsWith('ddpm')?'2026年10月9日':'2026年10月8日');
      if(slug.startsWith('ddpm'))await expect(page.locator('.collection-nav__header a')).toHaveText('理解 DDPM：原理与推导');
      await expect(page.locator('.post-content details,.post-content summary')).toHaveCount(0);
      const content=page.locator('.post-content');
      await expect(content).toHaveCSS('font-size','18px');
      if(item.display_math+item.inline_math){
        await expect(content.locator('mjx-container[display="true"]')).toHaveCount(item.display_math);
        await expect(content.locator('mjx-container:not([display="true"])')).toHaveCount(item.inline_math);
        const source=fs.readFileSync(item.target,'utf8');
        const expected=[...source.matchAll(/\$\$([\s\S]*?)\$\$|\\\(([\s\S]*?)\\\)/g)].map(m=>(m[1]??m[2]).trim());
        expect(await page.evaluate(()=>[...MathJax.startup.document.math].map(x=>x.math.trim()))).toEqual(expected);
      }
      await expect(content.locator('mjx-merror,[data-mjx-error]')).toHaveCount(0);
      await expect(content).not.toContainText('$$');
      expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
      expect(await content.locator('mjx-container').evaluateAll(xs=>xs.every(x=>x.getClientRects().length>0 && !x.closest('details')))).toBe(true);
      for(const id of baseline.find(x=>x.slug===slug).heading_ids)await expect(content.locator(`[id="${id}"]`)).toHaveCount(1);
      await expect(content).not.toContainText(/选读|按需查阅|可选验算|第一次可以不展开|正文到这里结束/);
      const boxes=await content.locator('mjx-container[display="true"]').evaluateAll(xs=>xs.map(x=>({left:x.getBoundingClientRect().left,right:x.getBoundingClientRect().right,overflow:getComputedStyle(x).overflowX})));
      for(const box of boxes){expect(box.left).toBeGreaterThanOrEqual(0);expect(box.right).toBeLessThanOrEqual(width);expect(box.overflow).toBe('auto');}
      if(width<768 && slug==='ddpm-3'){
        const scrolled=await content.locator('mjx-container[display="true"]').evaluateAll(xs=>{
          const wide=xs.find(x=>x.scrollWidth>x.clientWidth);
          if(!wide)return 0;
          wide.scrollLeft=wide.scrollWidth;return wide.scrollLeft;
        });
        expect(scrolled).toBeGreaterThan(0);
      }
      const ids=await content.locator('h2,h3').evaluateAll(xs=>xs.map(x=>x.id));
      expect(new Set(ids).size).toBe(ids.length);
      expect(await page.locator('.reading-toc a').evaluateAll(xs=>xs.map(x=>decodeURIComponent(x.hash.slice(1))))).toEqual(ids);
      expect(errors).toEqual([]);
    });
  }
  test(`Archive and collection order at ${width}px`,async({page,baseURL})=>{
    await page.setViewportSize({width,height:900});
    await page.goto(url(baseURL,'archives/'));
    const entries=page.locator('.archive-entry');
    await expect(entries).toHaveCount(9);
    await expect(entries.locator('h3')).toHaveText(['从 AE 到 VAE：让潜变量成为一个分布','ELBO：从似然下界到训练损失','理解 DDPM：原理与推导','DDIM：从边缘分布到跳步采样','扩散模型引导：CG 与 CFG','Score：噪声预测网络到底学到了什么','MiniMax H3 FL2VA：从首尾帧到音视频联合生成','DDPO：从扩散策略到在线强化学习','DPO：从相对偏好到直接策略优化']);
    expect(await entries.locator('time').evaluateAll(xs=>xs.map(x=>x.getAttribute('datetime')))).toEqual(['2026-10-08','2026-10-08','2026-10-09','2026-10-09','2026-10-12','2026-10-21','2026-10-28','2026-12-22','2026-12-22']);
    expect(await entries.locator('.entry-link').evaluateAll(xs=>xs.map(x=>new URL(x.href).pathname.split('/').filter(Boolean).slice(-2).join('/')))).toEqual(['posts/ae-to-vae','collections/elbo','collections/ddpm','collections/ddim','collections/guidance','posts/score','posts/minimax-h3-fl2va','collections/ddpo','collections/dpo']);
    expect(await entries.evaluateAll(xs=>xs.map(x=>x.className))).toEqual(Array(9).fill('archive-entry'));
    const styles=await entries.locator('h3').evaluateAll(xs=>xs.map(x=>({font:getComputedStyle(x).fontFamily,size:getComputedStyle(x).fontSize,weight:getComputedStyle(x).fontWeight,color:getComputedStyle(x).color})));
    for(const style of styles)expect(style).toEqual(styles[0]);
    await expect(page.locator('.archive-collections,.archive-standalone,details')).toHaveCount(0);
    await expect(page.locator('main')).not.toContainText('学习合集');
    await expect(page.locator('main')).not.toContainText('独立笔记');
    await expect(page.locator('main a[href$="/posts/ddpm-derivation/"]')).toHaveCount(0);
    for(const [id,count] of [['ddpm',4],['elbo',3],['ddim',5],['ddpo',3],['dpo',2]]){
      await page.locator(`.archive-entry a[href$="/collections/${id}/"]`).click();
      await expect(page).toHaveURL(url(baseURL,`collections/${id}/`));
      await expect(page.locator('.collection-count time')).toHaveAttribute('datetime',(id==='ddpo'||id==='dpo')?'2026-12-22':id==='elbo'?'2026-10-08':'2026-10-09');
      if(id==='ddpm')await expect(page.locator('h1')).toHaveText('理解 DDPM：原理与推导');
      const links=page.locator('.collection-episodes .episode-card');
      expect(await links.evaluateAll(xs=>xs.map(x=>new URL(x.href).pathname.split('/').filter(Boolean).at(-1)))).toEqual(Array.from({length:count},(_,i)=>`${id}-${i+1}`));
      expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
      await links.first().click();
      for(let i=1;i<=count;i++){
        await expect(page).toHaveURL(url(baseURL,`posts/${id}-${i}/`));
        await expect(page.locator('.collection-nav [aria-current="page"]')).toHaveText(new RegExp(`${i}`));
        await expect(page.locator('.collection-prev-next [rel="prev"]')).toHaveCount(i>1?1:0);
        await expect(page.locator('.collection-prev-next [rel="next"]')).toHaveCount(i<count?1:0);
        if(i<count)await page.locator('.collection-prev-next [rel="next"]').click();
      }
      await page.locator('.collection-nav__header a').click();
      await expect(page).toHaveURL(url(baseURL,`collections/${id}/`));
      await page.goBack();await expect(page).toHaveURL(url(baseURL,`posts/${id}-${count}/`));
      await page.goForward();await expect(page).toHaveURL(url(baseURL,`collections/${id}/`));
      await page.goto(url(baseURL,'archives/'));
    }
    await expect(page.locator('.archive-entry a[href$="/posts/ae-to-vae/"]')).toHaveCount(1);
    await expect(page.locator('.archive-entry a[href$="/collections/ddim/"]')).toHaveCount(1);
    expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
  });
}
test('direct proof anchors reach continuous content and remain usable after repeated navigation',async({page,baseURL})=>{
  await page.goto(url(baseURL,'posts/ddpm-3/'));
  const heading=page.locator('.post-content h3').filter({hasText:'先积分原图 再识别真实反向 KL'});
  const id=await heading.getAttribute('id');
  await page.goto('about:blank');
  await page.goto(url(baseURL,`posts/ddpm-3/#${encodeURIComponent(id)}`));
  await page.evaluate(()=>MathJax.startup.promise);
  await expect(heading).toBeVisible();await expect(heading).toBeInViewport();
  await expect(page.locator('.post-content details')).toHaveCount(0);
  const toc=page.locator('.reading-toc details');await toc.evaluate(el=>el.open=true);
  await toc.locator(`a[href="#${id}"]`).click();await expect(heading).toBeVisible();
});
test('home and RSS expose twenty-two releases without duplicate legacy or collection entries',async({page,request,baseURL})=>{
  await page.goto(baseURL);
  await expect(page.locator('.home-collections')).toHaveCount(0);
  await expect(page.locator('main')).not.toContainText('学习合集');
  await expect(page.locator('.post-entry')).toHaveCount(10);
  await expect(page.locator('.post-entry h2').first()).toHaveText('DPO（一）：从偏好模型到最优 Policy');
  const releaseLinks=await page.locator('.post-entry .entry-link').evaluateAll(xs=>xs.map(x=>x.href));
  await page.locator('.pagination .next').click();
  await expect(page).toHaveURL(url(baseURL,'page/2/'));
  await expect(page.locator('.post-entry')).toHaveCount(10);
  releaseLinks.push(...await page.locator('.post-entry .entry-link').evaluateAll(xs=>xs.map(x=>x.href)));
  await page.locator('.pagination .next').click();
  await expect(page).toHaveURL(url(baseURL,'page/3/'));
  await expect(page.locator('.post-entry')).toHaveCount(2);
  releaseLinks.push(...await page.locator('.post-entry .entry-link').evaluateAll(xs=>xs.map(x=>x.href)));
  expect(new Set(releaseLinks).size).toBe(22);
  await expect(page.locator('.pagination .next')).toHaveCount(0);
  await page.locator('.pagination .prev').click();
  await expect(page).toHaveURL(url(baseURL,'page/2/'));
  await page.locator('.pagination .prev').click();
  await expect(page).toHaveURL(baseURL);
  await expect(page.locator('[data-home-cover]')).toBeVisible();
  const rss=await (await request.get(url(baseURL,'index.xml'))).text();
  for(const item of manifest)expect(rss).toContain(`/posts/${item.target.split('/')[2]}/`);
  expect(rss).toContain('/posts/score/');
  expect(rss).toContain('/posts/minimax-h3-fl2va/');
  for(let i=1;i<=3;i++)expect(rss).toContain(`/posts/ddpo-${i}/`);
  expect(rss).not.toContain('/collections/ddpo/');
  for(let i=1;i<=2;i++)expect(rss).toContain(`/posts/dpo-${i}/`);
  expect(rss).not.toContain('/collections/dpo/');
  expect(rss).not.toContain('/posts/ddpm-derivation/');
  expect(rss).not.toContain('/collections/ddpm/');
  expect(rss).not.toContain('/collections/elbo/');
});
test('capture desktop and phone collection reading layouts',async({page,baseURL})=>{
  fs.mkdirSync('test-results/visual-review',{recursive:true});
  for(const width of [375,1440]){
    await page.setViewportSize({width,height:1000});
    for(const route of ['archives/','collections/ddpm/','posts/ddpm-2/','posts/elbo-3/']){
      await page.goto(url(baseURL,route));
      if(route.startsWith('posts/'))await expect(page.locator('.post-content mjx-container').first()).toBeVisible();
      await page.screenshot({path:`test-results/visual-review/${route.replaceAll('/','_')}${width}.png`,fullPage:route==='archives/'||route.startsWith('collections/')});
    }
    const derivation=page.locator('.post-content h3').filter({hasText:'一维高斯 KL 的公式从哪里来'});
    await derivation.scrollIntoViewIfNeeded();await expect(derivation).toBeVisible();
    await page.screenshot({path:`test-results/visual-review/continuous-derivation-${width}.png`});
  }
});

test('RSS uses the same requested dates as collection articles',async({request,baseURL})=>{
 const rss=await (await request.get(url(baseURL,'index.xml'))).text();
 for(const item of manifest){
   const slug=item.target.split('/')[2];
   const entry=[...rss.matchAll(/<item>([\s\S]*?)<\/item>/g)].map(m=>m[1]).find(x=>x.includes(`/posts/${slug}/`));
   expect(entry).toBeDefined();
   const date=entry.match(/<pubDate>(.*?)<\/pubDate>/)[1];
   expect(new Date(date).toISOString().slice(0,10)).toBe(slug.startsWith('ddpm')?'2026-10-09':'2026-10-08');
 }
});

for(const [slug,id,title] of [
 ['ddpm-2','选读两条方便训练的计算依据','两条方便训练的计算依据'],
 ['ddpm-3','选读完整推导与边界','完整推导与边界'],
 ['ddpm-4','选读原参数说明与采样算法完整表述','参数说明与完整采样算法']]){
 test(`${slug} retains the former section deep link`,async({page,baseURL})=>{
  await page.goto(url(baseURL,`posts/${slug}/#${encodeURIComponent(id)}`));
  await page.evaluate(()=>MathJax.startup.promise);
  const heading=page.locator(`[id="${id}"]`);
  await expect(heading).toHaveText(new RegExp(`^${title}#?$`));await expect(heading).toBeVisible();await expect(heading).toBeInViewport();
 });
}


for (const width of [375,1440]) for (const [series,answers] of [['ddpo',[4,4,5]],['dpo',[4,5]]]) for (const [index,answerCount] of answers.entries()) {
  const episode=index+1;
  test(`${series.toUpperCase()} episode ${episode} renders reviewed equations and final self-check at ${width}px`, async ({page,baseURL}) => {
    await page.setViewportSize({width,height:900});
    const errors=[]; page.on('pageerror',e=>errors.push(e.message));
    await page.goto(url(baseURL,`posts/${series}-${episode}/`));
    const content=page.locator('.post-content');
    const source=fs.readFileSync(`content/posts/${series}-${episode}/index.md`,'utf8');
    const expected=[...source.matchAll(/\$\$([\s\S]*?)\$\$|\\\(([\s\S]*?)\\\)/g)].map(m=>(m[1]??m[2]).trim());
    await expect(content.locator('mjx-container')).toHaveCount(expected.length);
    expect(await page.evaluate(()=>[...MathJax.startup.document.math].map(x=>x.math.trim()))).toEqual(expected);
    await expect(content.locator('mjx-merror,[data-mjx-error]')).toHaveCount(0);
    await expect(content.locator('h2').last()).toContainText('小结与自检');
    await expect(content.locator('p').filter({hasText:/^参考答案：/})).toHaveCount(answerCount);
    expect(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth)).toBe(true);
    expect(errors).toEqual([]);
  });
}
