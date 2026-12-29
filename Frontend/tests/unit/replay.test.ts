import { describe, it, expect, vi } from 'vitest'
import { mount } from '@vue/test-utils'
import { clock, initial, parseReplay } from '../../src/replay/model'
import Replay from '../../src/replay/Replay.vue'

describe('CPI replay', () => {
  it('validates the public artifact when supplied', () => {
    const release = import.meta.glob('../../src/replay/release.json', { eager: true, import: 'default' })
    for (const run of Object.values(release)) expect(parseReplay(run).mode).toBe('historical')
  })
  it('uses Beijing time independently of browser timezone', () => {
    expect(clock('2024-04-10T12:30:00Z')).toBe('20:30:00')
  })
  it('accepts an unscored run', () => {
    expect(parseReplay({ ...initial, evaluation: null }).evaluation).toBeNull()
  })
  it('rejects out-of-order steps and dangling evidence', () => {
    const d = structuredClone(initial)
    d.steps.reverse()
    expect(() => parseReplay(d)).toThrow()
    const a = structuredClone(initial)
    a.alerts[0]!.evidence = ['missing']
    expect(() => parseReplay(a)).toThrow()
  })
  it('rejects unsafe sources and alerts citing future evidence', () => {
    const a = structuredClone(initial)
    a.events[0]!.source_url = 'javascript:void(0)'
    expect(() => parseReplay(a)).toThrow()
    const b = structuredClone(initial)
    b.alerts[0]!.evidence = [b.events[2]!.id]
    expect(() => parseReplay(b)).toThrow()
  })
  it('keeps local confirmation separate from the original record', async () => {
    const scroll = vi.spyOn(window, 'scrollTo').mockImplementation(() => {})
    const app = mount(Replay, { props: { run: initial } })
    try {
      await app.findAll('nav button')[4]!.trigger('click')
      const submit = app.get('.actions .primary')
      expect(submit.attributes('disabled')).toBeDefined()
      for (const box of app.findAll('input[type=checkbox]')) await box.setValue(true)
      expect(submit.attributes('disabled')).toBeUndefined()
      await submit.trigger('click')
      expect(app.text()).toContain('复核报告已生成')
      expect(initial.alerts[0]!.status).toBe('PENDING')
      await app.get('select').setValue('1')
      expect(app.find('.report').exists()).toBe(false)
      await app.get('.actions .soft').trigger('click')
      expect(app.text()).toContain('已记录忽略决定')
    } finally {
      app.unmount()
      scroll.mockRestore()
    }
  })
})
