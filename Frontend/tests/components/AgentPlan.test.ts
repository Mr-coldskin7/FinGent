import { beforeEach, describe, expect, it } from 'vitest';
import { mount } from '@vue/test-utils';
import AgentPlan from '../../src/components/AgentPlan.vue';
import { canMove, loadPlans, moveAgent, planPayload, syncPlan } from '../../src/utils/plan';

describe('plan 规则', () => {
  it('跟随选中的角色增减', () => {
    expect(syncPlan([], ['a', 'b'])).toEqual([['a', 'b']]);
    expect(syncPlan([['a'], ['b']], ['b', 'c'])).toEqual([['b', 'c']]);
  });
  it('可以推后新开一步，也可以提前合并', () => {
    expect(moveAgent([['a', 'b']], 'b', 1)).toEqual([['a'], ['b']]);
    expect(moveAgent([['a'], ['b']], 'b', -1)).toEqual([['a', 'b']]);
  });
  it('独占首尾步时不能再往外移，步数有上限', () => {
    expect(canMove([['a'], ['b']], 'b', 1)).toBe(false);
    expect(canMove([['a'], ['b'], ['c'], ['d', 'e']], 'e', 1)).toBe(false);
  });
  it('全部并行时不发送 plan', () => {
    expect(planPayload([['a', 'b']])).toBeUndefined();
    expect(planPayload([['a'], ['b']])).toEqual([['a'], ['b']]);
  });
  it('损坏的本地数据不会报错', () => {
    localStorage.setItem('fingent.agentPlans', '{"x": [1], "y": [["a"]]}');
    expect(loadPlans()).toEqual({ y: [['a']] });
    localStorage.setItem('fingent.agentPlans', 'oops');
    expect(loadPlans()).toEqual({});
  });
});

describe('AgentPlan', () => {
  beforeEach(() => localStorage.clear());

  function mountPlan() {
    const w = mount(AgentPlan, {
      props: {
        selected: [] as string[],
        plan: [] as string[][],
        'onUpdate:plan': (p: string[][]) => void w?.setProps({ plan: p }),
        'onUpdate:selected': (s: string[]) => void w?.setProps({ selected: s }),
      },
    });
    return w;
  }

  it('调整顺序后保存，再从方案恢复', async () => {
    const w = mountPlan();
    await w.setProps({ selected: ['morefit', 'risk-manager'] });
    await w.get('[aria-expanded]').trigger('click');
    await w.get('[aria-label="风控分析 推后一步"]').trigger('click');
    expect(w.props('plan')).toEqual([['morefit'], ['risk-manager']]);

    await w.get('input').setValue('先看基本面');
    await w.get('form').trigger('submit');
    await w.setProps({ selected: [] });
    expect(w.props('plan')).toEqual([]);

    await w.findAll('button').find((b) => b.text() === '先看基本面')!.trigger('click');
    expect(w.props('plan')).toEqual([['morefit'], ['risk-manager']]);
    expect(w.props('selected')).toEqual(['morefit', 'risk-manager']);
  });

  it('只选一个角色且没有方案时不显示', () => {
    expect(mount(AgentPlan, { props: { selected: ['morefit'] } }).find('.agent-plan').exists()).toBe(false);
  });
});
