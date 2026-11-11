import { HttpErrorResponse } from '@angular/common/http';
import { Component, OnInit, inject, signal } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { ApiService } from '../api.service';
import { Company } from '../models';

@Component({
  selector: 'app-companies',
  imports: [FormsModule],
  template: `
    <h2>Companies</h2>
    <input type="search" name="search" placeholder="Search companies" [ngModel]="query()" (ngModelChange)="search($event)" />

    <form (ngSubmit)="save()">
      <input name="name" placeholder="Name" [(ngModel)]="form.name" required />
      <input name="website" placeholder="Website" [(ngModel)]="form.website" />
      <input name="industry" placeholder="Industry" [(ngModel)]="form.industry" />
      <button type="submit">{{ editingId() === null ? 'Add company' : 'Save company' }}</button>
      @if (editingId() !== null) {
        <button type="button" (click)="cancel()">Cancel</button>
      }
    </form>
    @if (error()) {
      <p class="error">{{ error() }}</p>
    }

    <table>
      <thead><tr><th>Name</th><th>Website</th><th>Industry</th><th></th></tr></thead>
      <tbody>
        @for (company of companies(); track company.id) {
          <tr>
            <td>{{ company.name }}</td>
            <td>{{ company.website }}</td>
            <td>{{ company.industry }}</td>
            <td>
              <button type="button" (click)="edit(company)">Edit</button>
              <button type="button" (click)="remove(company)">Delete</button>
            </td>
          </tr>
        } @empty {
          <tr><td colspan="4">No companies</td></tr>
        }
      </tbody>
    </table>
  `,
})
export class CompaniesComponent implements OnInit {
  private readonly api = inject(ApiService);

  readonly companies = signal<Company[]>([]);
  readonly query = signal('');
  readonly error = signal('');
  readonly editingId = signal<number | null>(null);
  form = { name: '', website: '', industry: '' };

  ngOnInit(): void {
    this.load();
  }

  load(): void {
    this.api.companies(this.query()).subscribe({
      next: (list) => this.companies.set(list),
      error: (err: HttpErrorResponse) => this.fail(err),
    });
  }

  search(q: string): void {
    this.query.set(q);
    this.load();
  }

  save(): void {
    const body = { name: this.form.name, website: this.form.website || null, industry: this.form.industry || null };
    this.api.saveCompany(this.editingId(), body).subscribe({
      next: () => {
        this.cancel();
        this.load();
      },
      error: (err: HttpErrorResponse) => this.fail(err),
    });
  }

  edit(company: Company): void {
    this.editingId.set(company.id);
    this.form = { name: company.name, website: company.website ?? '', industry: company.industry ?? '' };
  }

  cancel(): void {
    this.editingId.set(null);
    this.form = { name: '', website: '', industry: '' };
    this.error.set('');
  }

  remove(company: Company): void {
    this.api.deleteCompany(company.id).subscribe({
      next: () => this.load(),
      error: (err: HttpErrorResponse) => this.fail(err),
    });
  }

  private fail(err: HttpErrorResponse): void {
    this.error.set(`Request failed (${err.status})`);
  }
}
