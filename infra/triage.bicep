// Shared pieces of the advisory triage (triage/README.md): a private container for the export and the reports,
// Azure AI Content Safety for Prompt Shields, and the identity the triage VM uses for both. No keys: shared-key
// and API-key access are off, so every caller needs an Entra role. Kept between runs (no azslm-run tag).
//   python3 scripts/deploy.py deploy infra/triage.bicep --name triage

param location string = 'eastus2'

@description('F0 is free (5,000 text records per month); a subscription can have one F0 account.')
@allowed(['F0', 'S0'])
param contentSafetySku string = 'F0'

var suffix = uniqueString(resourceGroup().id)
var tags = { 'azslm-shared': 'triage' }

resource identity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: 'id-triage'
  location: location
  tags: tags
}

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: 'sttriage${suffix}'
  location: location
  tags: tags
  kind: 'StorageV2'
  sku: { name: 'Standard_LRS' }
  properties: {
    accessTier: 'Hot'
    allowBlobPublicAccess: false
    allowSharedKeyAccess: false
    defaultToOAuthAuthentication: true
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
  }

  resource blobs 'blobServices' = {
    name: 'default'
    properties: {
      // deleting the export or a report really deletes it
      deleteRetentionPolicy: { enabled: false }
      containerDeleteRetentionPolicy: { enabled: false }
    }

    resource container 'containers' = {
      name: 'triage'
      properties: { publicAccess: 'None' }
    }
  }
}

resource contentSafety 'Microsoft.CognitiveServices/accounts@2024-10-01' = {
  name: 'cs-triage-${suffix}'
  location: location
  tags: tags
  kind: 'ContentSafety'
  sku: { name: contentSafetySku }
  properties: {
    customSubDomainName: 'cs-triage-${suffix}' // required for Entra ID tokens
    disableLocalAuth: true
    publicNetworkAccess: 'Enabled'
  }
}

resource blobRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(storage::blobs::container.id, identity.id, 'blob-data-contributor')
  scope: storage::blobs::container
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', 'ba92f5b4-2d11-453d-a403-e96b0029c9fe')
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

resource contentSafetyRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(contentSafety.id, identity.id, 'cognitive-services-user')
  scope: contentSafety
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', 'a97b65f3-24c7-4388-baec-2e87135dc908')
    principalId: identity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

output storageAccount string = storage.name
output container string = storage::blobs::container.name
output contentSafetyEndpoint string = contentSafety.properties.endpoint
output identityName string = identity.name
output identityClientId string = identity.properties.clientId
