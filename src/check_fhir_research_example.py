"""Check the project's synthetic document skeleton; not a FHIR conformance validator."""
import argparse
import json
from pathlib import Path
from uuid import UUID
import xml.etree.ElementTree as ET

SOAP_TITLES = ['Subjective', 'Objective', 'Assessment', 'Plan', 'Research review notes']
XHTML = '{http://www.w3.org/1999/xhtml}'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(document):
    """Raise ValueError on project-scope violations; return a limited check summary."""
    require(isinstance(document, dict), 'Expected a JSON object')
    require(document.get('resourceType') == 'Bundle', 'Expected Bundle')
    require(document.get('type') == 'document', 'Expected document Bundle')
    identifier = document.get('identifier', {})
    require(identifier.get('system') and identifier.get('value'), 'Missing document identifier')
    require(document.get('timestamp'), 'Missing Bundle timestamp')
    entries = document.get('entry', [])
    require(len(entries) == 3, 'Example must contain Composition, Patient and Practitioner')
    resources = {}
    for entry in entries:
        url = entry.get('fullUrl', '')
        require(url.startswith('urn:uuid:'), 'Expected UUID fullUrl')
        try:
            UUID(url[9:])
        except ValueError as exc:
            raise ValueError('Invalid fullUrl UUID') from exc
        require(url not in resources, 'Duplicate fullUrl')
        resource = entry.get('resource', {})
        require(resource.get('id') == url[9:], 'Resource id and fullUrl must agree')
        resources[url] = resource
    composition = entries[0]['resource']
    require(composition.get('resourceType') == 'Composition', 'First entry must be Composition')
    require(composition.get('status') == 'preliminary', 'Research example must be preliminary')
    require('SYNTHETIC' in composition.get('title', ''), 'Missing synthetic title label')
    require(composition.get('date'), 'Missing Composition date')
    require(composition.get('type', {}).get('text'), 'Missing document type text')
    subject = composition.get('subject', {}).get('reference')
    authors = composition.get('author', [])
    require(subject in resources, 'Unresolved subject')
    require(resources[subject].get('resourceType') == 'Patient', 'Subject must be Patient')
    require(len(authors) == 1, 'Example needs one fictional author')
    author = authors[0].get('reference')
    require(author in resources, 'Unresolved author')
    require(resources[author].get('resourceType') == 'Practitioner', 'Author must be Practitioner')
    require({subject, author, entries[0]['fullUrl']} == set(resources), 'Unconnected resource')
    sections = composition.get('section', [])
    require([section.get('title') for section in sections] == SOAP_TITLES, 'Missing or reordered sections')
    for section in sections:
        narrative = section.get('text', {})
        require(narrative.get('status') == 'generated', 'Expected generated narrative')
        xml = narrative.get('div', '')
        require('<!' not in xml, 'Declarations are outside this example scope')
        try:
            root = ET.fromstring(xml)
        except ET.ParseError as exc:
            raise ValueError('Malformed XHTML narrative') from exc
        require(root.tag == XHTML + 'div', 'Expected XHTML div with namespace')
        for node in root.iter():
            require(node.tag in {XHTML + tag for tag in ('div', 'p', 'ul', 'li')}, 'Unsupported narrative element')
            require(not node.attrib, 'Narrative attributes are outside this example scope')
        require(''.join(root.itertext()).strip(), 'Empty narrative')
    return {'project_skeleton_checks': 'PASS', 'resources': 3,
            'official_fhir_validation': 'NOT RUN', 'clinical_correctness': 'NOT ASSESSED'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('example', type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check(json.loads(args.example.read_text(encoding='utf-8'))), indent=2))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.exit(1, f'Project example check failed: {exc}\n')


if __name__ == '__main__':
    main()
