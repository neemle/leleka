import { HttpErrorResponse } from '@angular/common/http';
import { Component, OnInit, computed, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { ApiService } from '../api.service';
import { Company, Contact, Deal, STAGES, Stage } from '../models';

interface DealForm {
  title: string;
  amount: number;
  stage: Stage;
  companyId: number | null;
  contactId: number | null;
}

const EMPTY: DealForm = { title: '', amount: 0, stage: 'lead', companyId: null, contactId: null };

@Component({
  selector: 'app-deals',
  imports: [FormsModule],
  template: `
    <h2>Deals</h2>
    <input type="search" name="search" placeholder="Search deals" [ngModel]="query()" (ngModelChange)="search($event)" />

    <form (ngSubmit)="save()">
      <input name="title" placeholder="Title" [(ngModel)]="form.title" required />
      <input name="amount" type="number" min="0" placeholder="Amount" [(ngModel)]="form.amount" />
      <select name="stage" [(ngModel)]="form.stage">
        @for (stage of stages; track stage) {
          <option [ngValue]="stage">{{ stage }}</option>
        }
      </select>
      <select name="companyId" [(ngModel)]="form.companyId">
        <option [ngValue]="null">No company</option>
        @for (company of companies(); track company.id) {
          <option [ngValue]="company.id">{{ company.name }}</option>
        }
      </select>
      <select name="contactId" [(ngModel)]="form.contactId">
        <option [ngValue]="null">No contact</option>
        @for (contact of contacts(); track contact.id) {
          <option [ngValue]="contact.id">{{ contact.name }}</option>
        }
      </select>
      <button type="submit">{{ editingId() === null ? 'Add deal' : 'Save deal' }}</button>
      @if (editingId() !== null) {
        <button type="button" (click)="cancel()">Cancel</button>
      }
    </form>
    @if (error()) {
      <p class="error">{{ error() }}</p>
    }

    <div class="board">
      @for (stage of stages; track stage) {
        <section class="column" [attr.data-stage]="stage">
          <h3>{{ stage }} ({{ byStage()[stage].length }})</h3>
          @for (deal of byStage()[stage]; track deal.id) {
            <article class="card">
              <strong>{{ deal.title }}</strong>
              <span>{{ deal.amount }}</span>
              <select [ngModel]="deal.stage" [name]="'move-' + deal.id" (ngModelChange)="move(deal, $event)">
                @for (target of stages; track target) {
                  <option [ngValue]="target">{{ target }}</option>
                }
              </select>
              <button type="button" (click)="edit(deal)">Edit</button>
              <button type="button" (click)="remove(deal)">Delete</button>
            </article>
          }
        </section>
      }
    </div>
  `,
})
export class DealsComponent implements OnInit {
  private readonly api = inject(ApiService);

  readonly stages = STAGES;
  readonly deals = signal<Deal[]>([]);
  readonly companies = signal<Company[]>([]);
  readonly contacts = signal<Contact[]>([]);
  readonly query = signal('');
  readonly error = signal('');
  readonly editingId = signal<number | null>(null);
  form: DealForm = { ...EMPTY };

  readonly byStage = computed(() => {
    const groups: Record<Stage, Deal[]> = { lead: [], qualified: [], proposal: [], won: [], lost: [] };
    for (const deal of this.deals()) groups[deal.stage].push(deal);
    return groups;
  });

  ngOnInit(): void {
    this.api.companies().subscribe({ next: (list) => this.companies.set(list), error: (err: HttpErrorResponse) => this.fail(err) });
    this.api.contacts().subscribe({ next: (list) => this.contacts.set(list), error: (err: HttpErrorResponse) => this.fail(err) });
    this.load();
  }

  load(): void {
    this.api.deals(this.query()).subscribe({
      next: (list) => this.deals.set(list),
      error: (err: HttpErrorResponse) => this.fail(err),
    });
  }

  search(q: string): void {
    this.query.set(q);
    this.load();
  }

  move(deal: Deal, stage: Stage): void {
    this.api.saveDeal(deal.id, { stage }).subscribe({
      next: () => this.load(),
      error: (err: HttpErrorResponse) => this.fail(err),
    });
  }

  save(): void {
    this.api.saveDeal(this.editingId(), { ...this.form, amount: Number(this.form.amount) || 0 }).subscribe({
      next: () => {
        this.cancel();
        this.load();
      },
      error: (err: HttpErrorResponse) => this.fail(err),
    });
  }

  edit(deal: Deal): void {
    this.editingId.set(deal.id);
    this.form = { title: deal.title, amount: deal.amount, stage: deal.stage, companyId: deal.companyId, contactId: deal.contactId };
  }

  cancel(): void {
    this.editingId.set(null);
    this.form = { ...EMPTY };
    this.error.set('');
  }

  remove(deal: Deal): void {
    this.api.deleteDeal(deal.id).subscribe({
      next: () => this.load(),
      error: (err: HttpErrorResponse) => this.fail(err),
    });
  }

  private fail(err: HttpErrorResponse): void {
    this.error.set(`Request failed (${err.status})`);
  }
}
