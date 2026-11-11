export const STAGES = ['lead', 'qualified', 'proposal', 'won', 'lost'] as const;
export type Stage = (typeof STAGES)[number];

export interface Company {
  id: number;
  name: string;
  website: string | null;
  industry: string | null;
}

export interface Contact {
  id: number;
  name: string;
  email: string | null;
  phone: string | null;
  companyId: number | null;
}

export interface Deal {
  id: number;
  title: string;
  amount: number;
  stage: Stage;
  companyId: number | null;
  contactId: number | null;
}
