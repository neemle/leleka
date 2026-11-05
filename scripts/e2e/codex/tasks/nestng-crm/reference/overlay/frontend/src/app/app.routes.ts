import { Routes } from '@angular/router';
import { CompaniesComponent } from './companies/companies';
import { ContactsComponent } from './contacts/contacts';
import { DealsComponent } from './deals/deals';

export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'deals' },
  { path: 'companies', component: CompaniesComponent },
  { path: 'contacts', component: ContactsComponent },
  { path: 'deals', component: DealsComponent },
  { path: '**', redirectTo: 'deals' },
];
