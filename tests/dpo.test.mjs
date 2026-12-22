import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

const read = path => {
  const source = fs.readFileSync(path, 'utf8');
  return {meta: JSON.parse(source.slice(0, source.indexOf('\n}\n') + 2)), source};
};

test('DPO collection and both ordered episodes are published together', () => {
  const {meta: collection} = read('content/collections/dpo/index.md');
  assert.equal(collection.collectionId, 'dpo');
  assert.equal(collection.draft, false);
  assert.equal(collection.prerequisite, '/collections/ddpo');
  for (let episode = 1; episode <= 2; episode++) {
    const {meta, source} = read(`content/posts/dpo-${episode}/index.md`);
    assert.equal(meta.collection, 'dpo');
    assert.equal(meta.episode, episode);
    assert.equal(meta.draft, false);
    assert.equal(meta.math, true);
    assert.equal(meta.date, collection.date);
    assert.equal(source.match(/^## .+$/gm).at(-1), '## 小结与自检');
    assert.equal((source.match(/^\*\*问题 \d+/gm) || []).length, episode === 2 ? 5 : 4);
    assert.equal((source.match(/^参考答案：/gm) || []).length, episode === 2 ? 5 : 4);
  }
});
