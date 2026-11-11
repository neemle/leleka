import { INestApplication } from '@nestjs/common';
import { Test } from '@nestjs/testing';
import request from 'supertest';
import { AppModule } from '../src/app.module';
import { configureApp } from '../src/configure-app';

describe('CRM API (e2e)', () => {
  let app: INestApplication;
  let http: ReturnType<INestApplication['getHttpServer']>;

  beforeEach(async () => {
    const moduleRef = await Test.createTestingModule({ imports: [AppModule] }).compile();
    app = moduleRef.createNestApplication();
    configureApp(app);
    await app.init();
    http = app.getHttpServer();
  });

  afterEach(async () => {
    await app.close();
  });

  const post = (path: string, body: object) => request(http).post(path).send(body);

  describe('companies', () => {
    it('creates, reads, updates and deletes a company', async () => {
      const created = await post('/api/companies', { name: 'Acme', website: 'https://acme.test', industry: 'Tools' }).expect(201);
      expect(created.body).toEqual({ id: 1, name: 'Acme', website: 'https://acme.test', industry: 'Tools' });
      await request(http).get('/api/companies/1').expect(200).expect(created.body);
      const updated = await request(http).put('/api/companies/1').send({ industry: 'Hardware' }).expect(200);
      expect(updated.body).toMatchObject({ id: 1, name: 'Acme', industry: 'Hardware' });
      await request(http).delete('/api/companies/1').expect(204);
      await request(http).get('/api/companies/1').expect(404);
    });

    it('requires a name', async () => {
      await post('/api/companies', { website: 'x' }).expect(400);
      await post('/api/companies', { name: '' }).expect(400);
      await post('/api/companies', { name: 5 }).expect(400);
    });

    it('answers 404 for an unknown id', async () => {
      await request(http).get('/api/companies/99').expect(404);
      await request(http).put('/api/companies/99').send({ name: 'x' }).expect(404);
      await request(http).delete('/api/companies/99').expect(404);
    });

    it('searches by name, case-insensitively', async () => {
      await post('/api/companies', { name: 'Acme Corp' });
      await post('/api/companies', { name: 'Globex' });
      const res = await request(http).get('/api/companies?q=ACME').expect(200);
      expect(res.body.map((c: { name: string }) => c.name)).toEqual(['Acme Corp']);
    });
  });

  describe('contacts', () => {
    it('creates, updates and deletes a contact', async () => {
      await post('/api/companies', { name: 'Acme' });
      const created = await post('/api/contacts', { name: 'Ann', email: 'ann@acme.test', phone: '123', companyId: 1 }).expect(201);
      expect(created.body).toEqual({ id: 1, name: 'Ann', email: 'ann@acme.test', phone: '123', companyId: 1 });
      const updated = await request(http).put('/api/contacts/1').send({ phone: '999', companyId: null }).expect(200);
      expect(updated.body).toMatchObject({ phone: '999', companyId: null });
      await request(http).delete('/api/contacts/1').expect(204);
      await request(http).get('/api/contacts/1').expect(404);
    });

    it('validates name, email and company reference', async () => {
      await post('/api/contacts', {}).expect(400);
      await post('/api/contacts', { name: 'Bob', email: 'not-an-email' }).expect(400);
      await post('/api/contacts', { name: 'Bob', companyId: 42 }).expect(400);
    });

    it('searches by name or email', async () => {
      await post('/api/contacts', { name: 'Ann', email: 'ann@one.test' });
      await post('/api/contacts', { name: 'Bob', email: 'bob@two.test' });
      const byName = await request(http).get('/api/contacts?q=an').expect(200);
      expect(byName.body).toHaveLength(1);
      const byEmail = await request(http).get('/api/contacts?q=TWO.test').expect(200);
      expect(byEmail.body.map((c: { name: string }) => c.name)).toEqual(['Bob']);
    });
  });

  describe('deals', () => {
    it('applies defaults', async () => {
      const res = await post('/api/deals', { title: 'Renewal' }).expect(201);
      expect(res.body).toEqual({ id: 1, title: 'Renewal', amount: 0, stage: 'lead', companyId: null, contactId: null });
    });

    it('rejects bad input', async () => {
      await post('/api/deals', {}).expect(400);
      await post('/api/deals', { title: 'x', amount: 'lots' }).expect(400);
      await post('/api/deals', { title: 'x', amount: -1 }).expect(400);
      await post('/api/deals', { title: 'x', stage: 'maybe' }).expect(400);
      await post('/api/deals', { title: 'x', contactId: 7 }).expect(400);
    });

    it('moves a deal between stages and rejects an invalid stage', async () => {
      await post('/api/deals', { title: 'Renewal', amount: 100 });
      await request(http).put('/api/deals/1').send({ stage: 'proposal' }).expect(200).expect((r) => expect(r.body.stage).toBe('proposal'));
      await request(http).put('/api/deals/1').send({ stage: 'nope' }).expect(400);
    });

    it('filters by stage and q', async () => {
      await post('/api/deals', { title: 'Alpha deal', stage: 'won' });
      await post('/api/deals', { title: 'Beta deal', stage: 'won' });
      await post('/api/deals', { title: 'Alpha two', stage: 'lost' });
      const won = await request(http).get('/api/deals?stage=won').expect(200);
      expect(won.body).toHaveLength(2);
      const both = await request(http).get('/api/deals?stage=won&q=alpha').expect(200);
      expect(both.body.map((d: { title: string }) => d.title)).toEqual(['Alpha deal']);
      await request(http).get('/api/deals?stage=bogus').expect(400);
    });

    it('answers 404 for an unknown id', async () => {
      await request(http).get('/api/deals/5').expect(404);
      await request(http).delete('/api/deals/5').expect(404);
    });
  });

  describe('pipeline and references', () => {
    it('reports count and amount for every stage', async () => {
      await post('/api/deals', { title: 'a', amount: 10, stage: 'won' });
      await post('/api/deals', { title: 'b', amount: 2.5, stage: 'won' });
      await post('/api/deals', { title: 'c' });
      const res = await request(http).get('/api/pipeline').expect(200);
      expect(res.body).toEqual({
        lead: { count: 1, amount: 0 },
        qualified: { count: 0, amount: 0 },
        proposal: { count: 0, amount: 0 },
        won: { count: 2, amount: 12.5 },
        lost: { count: 0, amount: 0 },
      });
    });

    it('clears references when a company or a contact is deleted, without deleting deals', async () => {
      await post('/api/companies', { name: 'Acme' });
      await post('/api/contacts', { name: 'Ann', companyId: 1 });
      await post('/api/deals', { title: 'd', companyId: 1, contactId: 1 });
      await request(http).delete('/api/contacts/1').expect(204);
      await request(http).get('/api/deals/1').expect(200).expect((r) => expect(r.body).toMatchObject({ companyId: 1, contactId: null }));
      await request(http).delete('/api/companies/1').expect(204);
      await request(http).get('/api/deals/1').expect(200).expect((r) => expect(r.body).toMatchObject({ companyId: null, contactId: null }));
    });

    it('nulls the company of a contact when the company is deleted', async () => {
      await post('/api/companies', { name: 'Acme' });
      await post('/api/contacts', { name: 'Ann', companyId: 1 });
      await request(http).delete('/api/companies/1').expect(204);
      await request(http).get('/api/contacts/1').expect(200).expect((r) => expect(r.body.companyId).toBeNull());
    });
  });
});
