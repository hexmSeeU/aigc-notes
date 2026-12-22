import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

const read = path => {
  const source = fs.readFileSync(path, 'utf8');
  return {meta: JSON.parse(source.slice(0, source.indexOf('\n}\n') + 2)), source};
};

test('DDPO collection and all three ordered episodes are published together', () => {
  const {meta: collection} = read('content/collections/ddpo/index.md');
  assert.equal(collection.collectionId, 'ddpo');
  assert.equal(collection.draft, false);
  assert.equal(collection.prerequisite, '/collections/ddpm');
  for (let episode = 1; episode <= 3; episode++) {
    const {meta, source} = read(`content/posts/ddpo-${episode}/index.md`);
    assert.equal(meta.collection, 'ddpo');
    assert.equal(meta.episode, episode);
    assert.equal(meta.draft, false);
    assert.equal(meta.math, true);
    assert.equal(meta.date, collection.date);
    assert.equal(source.match(/^## .+$/gm).at(-1), '## 小结与自检');
    assert.equal((source.match(/^\*\*问题 \d+/gm) || []).length, episode === 3 ? 5 : 4);
    assert.equal((source.match(/^参考答案：/gm) || []).length, episode === 3 ? 5 : 4);
  }
});
