// The experiments list by walk: after any sort, each walk's recordings stay
// right under their walk (in the sorted order among themselves). Rows of no
// walk, or whose walk row is filtered out, keep their place at the end.
var dagfuncs = (window.dashAgGridFunctions = window.dashAgGridFunctions || {});

dagfuncs.walkOrder = function (params) {
  var nodes = params.nodes, heads = [], children = {}, out = [], used = {};
  nodes.forEach(function (node) {
    var d = node.data || {};
    if (d.kind === "experiment" && d.walk) {
      (children[d.walk] = children[d.walk] || []).push(node);
    } else {
      heads.push(node);
    }
  });
  heads.forEach(function (node) {
    out.push(node);
    var d = node.data || {};
    if (d.kind === "walk") {
      (children[d.walk] || []).forEach(function (c) { out.push(c); });
      used[d.walk] = true;
    }
  });
  Object.keys(children).forEach(function (walk) {
    if (!used[walk]) children[walk].forEach(function (c) { out.push(c); });
  });
  nodes.length = 0;
  out.forEach(function (node) { nodes.push(node); });
};
