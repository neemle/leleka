import { BadRequestException, Injectable, NotFoundException } from '@nestjs/common';
import { Company, Contact, Deal } from './models';

/** In-memory storage for all three resources; ids are integers that are never reused. */
@Injectable()
export class StoreService {
  companies = new Map<number, Company>();
  contacts = new Map<number, Contact>();
  deals = new Map<number, Deal>();
  private seq = { companies: 1, contacts: 1, deals: 1 };

  nextId(kind: 'companies' | 'contacts' | 'deals'): number {
    return this.seq[kind]++;
  }

  requireCompany(id: number): Company {
    const found = this.companies.get(id);
    if (!found) throw new NotFoundException(`company ${id} not found`);
    return found;
  }

  requireContact(id: number): Contact {
    const found = this.contacts.get(id);
    if (!found) throw new NotFoundException(`contact ${id} not found`);
    return found;
  }

  requireDeal(id: number): Deal {
    const found = this.deals.get(id);
    if (!found) throw new NotFoundException(`deal ${id} not found`);
    return found;
  }

  /** A reference that is given (not null or undefined) must point at an existing record. */
  checkCompanyRef(id: number | null | undefined): void {
    if (id !== null && id !== undefined && !this.companies.has(id)) throw new BadRequestException(`companyId ${id} does not exist`);
  }

  checkContactRef(id: number | null | undefined): void {
    if (id !== null && id !== undefined && !this.contacts.has(id)) throw new BadRequestException(`contactId ${id} does not exist`);
  }
}
