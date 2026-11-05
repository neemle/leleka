import { HttpErrorResponse } from '@angular/common/http';
import { Component, OnInit, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { ApiService } from '../api.service';
import { Company, Contact } from '../models';

interface ContactForm {
  name: string;
  email: string;
  phone: string;
  companyId: number | null;
}

const EMPTY: ContactForm = { name: '', email: '', phone: '', companyId: null };

@Component({
  selector: 'app-contacts',
  imports: [FormsModule],
  template: `
    <h2>Contacts</h2>
    <input type="search" name="search" placeholder="Search contacts" [ngModel]="query()" (ngModelChange)="search($event)" />

    <form (ngSubmit)="save()">
      <input name="name" placeholder="Name" [(ngModel)]="form.name" required />
      <input name="email" placeholder="Email" [(ngModel)]="form.email" />
      <input name="phone" placeholder="Phone" [(ngModel)]="form.phone" />
      <select name="companyId" [(ngModel)]="form.companyId">
        <option [ngValue]="null">No company</option>
        @for (company of companies(); track company.id) {
          <option [ngValue]="company.id">{{ company.name }}</option>
        }
      </select>
      <button type="submit">{{ editingId() === null ? 'Add contact' : 'Save contact' }}</button>
      @if (editingId() !== null) {
        <button type="button" (click)="cancel()">Cancel</button>
      }
    </form>
    @if (error()) {
      <p class="error">{{ error() }}</p>
    }

    <table>
      <thead><tr><th>Name</th><th>Email</th><th>Phone</th><th>Company</th><th></th></tr></thead>
      <tbody>
        @for (contact of contacts(); track contact.id) {
          <tr>
            <td>{{ contact.name }}</td>
            <td>{{ contact.email }}</td>
            <td>{{ contact.phone }}</td>
            <td>{{ companyName(contact.companyId) }}</td>
            <td>
              <button type="button" (click)="edit(contact)">Edit</button>
              <button type="button" (click)="remove(contact)">Delete</button>
            </td>
          </tr>
        } @empty {
          <tr><td colspan="5">No contacts</td></tr>
        }
      </tbody>
    </table>
  `,
})
export class ContactsComponent implements OnInit {
  private readonly api = inject(ApiService);

  readonly contacts = signal<Contact[]>([]);
  readonly companies = signal<Company[]>([]);
  readonly query = signal('');
  readonly error = signal('');
  readonly editingId = signal<number | null>(null);
  form: ContactForm = { ...EMPTY };

  ngOnInit(): void {
    this.api.companies().subscribe({ next: (list) => this.companies.set(list), error: (err: HttpErrorResponse) => this.fail(err) });
    this.load();
  }

  load(): void {
    this.api.contacts(this.query()).subscribe({
      next: (list) => this.contacts.set(list),
      error: (err: HttpErrorResponse) => this.fail(err),
    });
  }

  search(q: string): void {
    this.query.set(q);
    this.load();
  }

  companyName(id: number | null): string {
    return this.companies().find((c) => c.id === id)?.name ?? '';
  }

  save(): void {
    const body = { name: this.form.name, email: this.form.email || null, phone: this.form.phone || null, companyId: this.form.companyId };
    this.api.saveContact(this.editingId(), body).subscribe({
      next: () => {
        this.cancel();
        this.load();
      },
      error: (err: HttpErrorResponse) => this.fail(err),
    });
  }

  edit(contact: Contact): void {
    this.editingId.set(contact.id);
    this.form = { name: contact.name, email: contact.email ?? '', phone: contact.phone ?? '', companyId: contact.companyId };
  }

  cancel(): void {
    this.editingId.set(null);
    this.form = { ...EMPTY };
    this.error.set('');
  }

  remove(contact: Contact): void {
    this.api.deleteContact(contact.id).subscribe({
      next: () => this.load(),
      error: (err: HttpErrorResponse) => this.fail(err),
    });
  }

  private fail(err: HttpErrorResponse): void {
    this.error.set(`Request failed (${err.status})`);
  }
}
