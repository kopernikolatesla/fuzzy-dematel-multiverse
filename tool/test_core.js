// node tool/test_core.js : checks the browser core on a small example (prints groups and verdicts)
const c = require('./core.js');
const ex = [[[0,2,3,1],[1,0,2,3],[0,1,0,2],[1,0,1,0]],[[0,3,3,1],[1,0,3,2],[1,1,0,3],[0,1,1,0]],[[0,2,4,2],[2,0,2,3],[0,2,0,2],[1,0,2,0]]];
const sc = c.SCALES.li.t, a = c.analyse(c.aggregate(ex, sc), ex, sc);
a.rows.forEach(r => console.log(r.i, r.E.toFixed(4), r.verdict));
