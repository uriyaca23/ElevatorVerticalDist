// dash-ag-grid 31.3.0 on Dash 3 and later.
//
// That grid was built for Dash 2, which handed every component a
// `loading_state`. Dash 3 stopped doing so, and the grid reads
// `prevProps.loading_state.is_loading` each time it updates: the first update
// (a page's rows arriving, a search) throws "Cannot read properties of
// undefined (reading 'is_loading')", and the page falls back to the first
// screen. A default `loading_state` gives it something to read. Dash loads
// this file after the grid's own script and before it draws anything.
(function () {
  var grid = window.dash_ag_grid && window.dash_ag_grid.AgGrid;
  if (!grid || (grid.defaultProps && grid.defaultProps.loading_state)) return;
  grid.defaultProps = Object.assign({}, grid.defaultProps, {loading_state: {is_loading: false}});
})();
