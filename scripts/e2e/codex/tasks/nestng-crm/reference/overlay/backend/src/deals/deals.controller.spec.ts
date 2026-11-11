import { BadRequestException, NotFoundException } from '@nestjs/common';
import { StoreService } from '../common/store.service';
import { CompaniesController } from '../companies/companies.controller';
import { PipelineController } from '../pipeline/pipeline.controller';
import { DealsController } from './deals.controller';

describe('DealsController', () => {
  let store: StoreService;
  let deals: DealsController;
  let companies: CompaniesController;
  let pipeline: PipelineController;

  beforeEach(() => {
    store = new StoreService();
    deals = new DealsController(store);
    companies = new CompaniesController(store);
    pipeline = new PipelineController(store);
  });

  it('creates a deal with defaults', () => {
    expect(deals.create({ title: 'First' })).toEqual({ id: 1, title: 'First', amount: 0, stage: 'lead', companyId: null, contactId: null });
  });

  it('never reuses ids', () => {
    const a = deals.create({ title: 'a' });
    deals.remove(a.id);
    expect(deals.create({ title: 'b' }).id).toBe(2);
  });

  it('rejects an unknown company reference', () => {
    expect(() => deals.create({ title: 'x', companyId: 99 })).toThrow(BadRequestException);
  });

  it('throws NotFound for an unknown id', () => {
    expect(() => deals.get(5)).toThrow(NotFoundException);
  });

  it('filters by stage and by text together', () => {
    deals.create({ title: 'Big Renewal', stage: 'won', amount: 10 });
    deals.create({ title: 'Small renewal', stage: 'lead', amount: 1 });
    deals.create({ title: 'Other', stage: 'won', amount: 5 });
    expect(deals.list('renewal', 'won').map((d) => d.title)).toEqual(['Big Renewal']);
    expect(() => deals.list(undefined, 'bogus')).toThrow(BadRequestException);
  });

  it('summarises the pipeline for every stage', () => {
    deals.create({ title: 'a', stage: 'won', amount: 10 });
    deals.create({ title: 'b', stage: 'won', amount: 5.5 });
    deals.create({ title: 'c' });
    expect(pipeline.pipeline()).toEqual({
      lead: { count: 1, amount: 0 },
      qualified: { count: 0, amount: 0 },
      proposal: { count: 0, amount: 0 },
      won: { count: 2, amount: 15.5 },
      lost: { count: 0, amount: 0 },
    });
  });

  it('clears the company reference of a deal when the company is deleted', () => {
    const company = companies.create({ name: 'Acme' });
    const deal = deals.create({ title: 'd', companyId: company.id });
    companies.remove(company.id);
    expect(deals.get(deal.id).companyId).toBeNull();
  });
});
