/* The sensor graphs' move / zoom buttons (clientside: they only change
 * what the graph shows). An x change reaches the server through the
 * graph's relayoutData, which redraws the traces for the new range. */
window.dash_clientside = Object.assign({}, window.dash_clientside, {
  graph: {
    move: function () {
      const ctx = window.dash_clientside.callback_context;
      const fired = ((ctx.triggered || [])[0] || {}).prop_id || "";
      const button = fired.split(".")[0];
      const gd = document.querySelector("#sensors .js-plotly-plot");
      if (!button || !gd || !gd._fullLayout || !window.Plotly) {
        return window.dash_clientside.no_update;
      }
      const L = gd._fullLayout;
      const update = {};
      if (["pan-left", "pan-right", "zoom-x-in", "zoom-x-out"].includes(button)) {
        const ax = L.xaxis;                      // the others match it
        const lo = ax.r2l(ax.range[0]), hi = ax.r2l(ax.range[1]);
        const span = hi - lo, mid = (lo + hi) / 2;
        let a = lo, b = hi;
        if (button === "pan-left") { a = lo - span / 2; b = hi - span / 2; }
        if (button === "pan-right") { a = lo + span / 2; b = hi + span / 2; }
        if (button === "zoom-x-in") { a = mid - span / 4; b = mid + span / 4; }
        if (button === "zoom-x-out") { a = mid - span; b = mid + span; }
        update["xaxis.range"] = [ax.l2r(a), ax.l2r(b)];
      } else {
        Object.keys(L).filter((k) => /^yaxis\d*$/.test(k)).forEach((k) => {
          const ax = L[k];
          if (!ax || !ax.range || ax.visible === false) return;
          if (button === "zoom-y-auto") { update[k + ".autorange"] = true; return; }
          const lo = ax.range[0], hi = ax.range[1];
          const half = (hi - lo) / 2, mid = (lo + hi) / 2;
          const k2 = button === "zoom-y-in" ? 0.5 : 2;
          update[k + ".range"] = [mid - half * k2, mid + half * k2];
        });
      }
      window.Plotly.relayout(gd, update);
      return Date.now();
    },
  },
});
