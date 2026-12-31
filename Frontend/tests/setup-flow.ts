/** vue-flow measures nodes; happy-dom has no layout, so the canvas is replaced by its node slots. */
import { defineComponent, h, type PropType } from 'vue';
export const VueFlow = defineComponent({
  props: { nodes: { type: Array as PropType<{ id: string; type: string }[]>, default: () => [] }, edges: { type: Array as PropType<{ id: string }[]>, default: () => [] } },
  emits: ['node-click', 'connect'],
  setup: (props, { slots, emit }) => () => h('div', { 'data-edges': props.edges.map((e) => e.id).join(' ') },
    props.nodes.map((n) => h('div', { 'data-node': n.id, onClick: () => emit('node-click', { node: n }) }, slots[`node-${n.type}`]?.({ id: n.id })))),
});
export const useVueFlow = () => ({
  fitView() {}, onPaneReady() {}, screenToFlowCoordinate: (p: { x: number; y: number }) => p, viewport: { value: { x: 0, y: 0, zoom: 1 } },
});
export const Handle = { template: '<i />' };
export const Position = { Left: 'left', Right: 'right' };
