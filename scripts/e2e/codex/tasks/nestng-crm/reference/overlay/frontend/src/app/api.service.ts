import { HttpClient, HttpParams } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { Company, Contact, Deal } from './models';

type Resource = 'companies' | 'contacts' | 'deals';

/** Thin typed wrapper over the REST API of the backend (the dev server proxies /api to it). */
@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);

  private list<T>(resource: Resource, q: string): Observable<T[]> {
    let params = new HttpParams();
    if (q.trim()) params = params.set('q', q.trim());
    return this.http.get<T[]>(`/api/${resource}`, { params });
  }

  companies(q = ''): Observable<Company[]> {
    return this.list<Company>('companies', q);
  }
  saveCompany(id: number | null, body: Partial<Company>): Observable<Company> {
    return id === null ? this.http.post<Company>('/api/companies', body) : this.http.put<Company>(`/api/companies/${id}`, body);
  }
  deleteCompany(id: number): Observable<void> {
    return this.http.delete<void>(`/api/companies/${id}`);
  }

  contacts(q = ''): Observable<Contact[]> {
    return this.list<Contact>('contacts', q);
  }
  saveContact(id: number | null, body: Partial<Contact>): Observable<Contact> {
    return id === null ? this.http.post<Contact>('/api/contacts', body) : this.http.put<Contact>(`/api/contacts/${id}`, body);
  }
  deleteContact(id: number): Observable<void> {
    return this.http.delete<void>(`/api/contacts/${id}`);
  }

  deals(q = ''): Observable<Deal[]> {
    return this.list<Deal>('deals', q);
  }
  saveDeal(id: number | null, body: Partial<Deal>): Observable<Deal> {
    return id === null ? this.http.post<Deal>('/api/deals', body) : this.http.put<Deal>(`/api/deals/${id}`, body);
  }
  deleteDeal(id: number): Observable<void> {
    return this.http.delete<void>(`/api/deals/${id}`);
  }
}
